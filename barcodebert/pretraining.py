#!/usr/bin/env python

import builtins
import math
import os
import shutil
import time
from datetime import datetime
from socket import gethostname

from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim
from torch import nn
from torch.utils.data.distributed import DistributedSampler
from transformers import BertConfig, BertForTokenClassification

from barcodebert import utils
from barcodebert.model_factory import build_model
from barcodebert.masking import MASK_MODES, draw_mask
from barcodebert.objectives import Projector, sequence_loss
from barcodebert.datasets import DNADataset
from barcodebert.io import get_project_root, safe_save_model


BASE_BATCH_SIZE = 64


class _NullEvent:
    """Stand-in for ``torch.cuda.Event`` so the loop also runs on CPU."""

    def record(self):
        return None

    def elapsed_time(self, other):
        return 0.0


def _timing_event():
    """A recorded CUDA timing event, or a no-op stand-in when there is no GPU."""
    if torch.cuda.is_available():
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev
    return _NullEvent()


LOG_FILE = None


def setup_logger(log_path):
    global LOG_FILE

    if LOG_FILE is not None:
        return

    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    LOG_FILE = open(log_path, "a", buffering=1)

    LOG_FILE.write("\n")
    LOG_FILE.write("=" * 80 + "\n")
    LOG_FILE.write(f"Training session started: {datetime.now()}\n")
    LOG_FILE.write("=" * 80 + "\n\n")


def print(*args, **kwargs):
    builtins.print(*args, **kwargs)

    global LOG_FILE

    if LOG_FILE is None:
        return

    kwargs2 = kwargs.copy()
    kwargs2["file"] = LOG_FILE

    builtins.print(*args, **kwargs2)


def run(config):
    r"""
    Run training job (one worker if using distributed training).

    Parameters
    ----------
    config : argparse.Namespace or OmegaConf
        The configuration for this experiment.
    """
    if config.log_wandb:
        # Lazy import of wandb, since logging to wandb is optional
        import wandb

    if config.seed is not None:
        utils.set_rng_seeds_fixed(config.seed)

    if config.deterministic:
        print("Running in deterministic cuDNN mode. Performance may be slower, but more reproducible.")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # DISTRIBUTION ============================================================
    # Setup for distributed training
    utils.setup_slurm_distributed()
    config.world_size = int(os.environ.get("WORLD_SIZE", 1))
    config.distributed = utils.check_is_distributed()

    if config.world_size > 1 and not config.distributed:
        raise EnvironmentError(
            f"WORLD_SIZE is {config.world_size}, but not all other required"
            " environment variables for distributed training are set."
        )
    # Work out the total batch size depending on the number of GPUs we are using
    config.batch_size = config.batch_size_per_gpu * config.world_size

    # Check which device to use. Decided BEFORE the process group exists,
    # because the backend depends on it (NCCL needs CUDA; gloo is the CPU
    # fallback that lets a 2-process run be smoke-tested without GPUs).
    use_cuda = not config.no_cuda and torch.cuda.is_available()
    if not use_cuda and not config.no_cuda:
        raise EnvironmentError(
            "Pretraining requires CUDA. Pass --no-cuda if you deliberately want a "
            "(very slow) CPU run, e.g. to smoke-test the pipeline."
        )

    if config.distributed:
        # For multiprocessing distributed training, gpu rank needs to be
        # set to the global rank among all the processes.
        config.global_rank = int(os.environ["RANK"])
        config.local_rank = int(os.environ["LOCAL_RANK"])
        if use_cuda:
            if config.local_rank >= torch.cuda.device_count():
                raise EnvironmentError(
                    f"LOCAL_RANK={config.local_rank} but only {torch.cuda.device_count()} GPU(s) are "
                    f"visible. Launch with --nproc_per_node={torch.cuda.device_count()} or fewer."
                )
            # Pin this process to its own GPU *before* NCCL is initialised.
            # Without this every rank opens a CUDA context on GPU 0 (wasting
            # ~300-500 MB there, which is enough to OOM a 16 GB T4 at batch
            # 256) and NCCL may try to build its communicator on the wrong card.
            torch.cuda.set_device(config.local_rank)
            utils.apply_nccl_workarounds()
        print(
            f"Rank {config.global_rank} of {config.world_size} on {gethostname()}"
            f" (local GPU {config.local_rank} of {torch.cuda.device_count()})."
            f" Communicating with master at {os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
            flush=True,
        )
        utils.init_distributed(use_cuda=use_cuda, local_rank=config.local_rank)
    else:
        config.global_rank = 0

    # Suppress printing if this is not the master process for the node
    if config.distributed and config.global_rank != 0:

        def print_pass(*args, **kwargs):
            pass

        builtins.print = print_pass

    print()
    print("Configuration:")
    print()
    print(config)
    print()
    print(f"Found {torch.cuda.device_count()} GPUs and {utils.get_num_cpu_available()} CPUs.")

    if not use_cuda:
        device = "cpu"
    elif config.local_rank is not None:
        device = f"cuda:{config.local_rank}"
        torch.cuda.set_device(config.local_rank)
    else:
        device = "cuda"

    if use_cuda:
        # Every barcode is padded to the same --max-len, so cuDNN can benchmark
        # the convolution algorithms once and reuse them for the whole run.
        torch.backends.cudnn.benchmark = not config.deterministic

    print(f"Using device {device}", flush=True)

    # LOAD PRE-EMPTION CHECKPOINT =============================================
    checkpoint = None
    config.model_output_dir = None
    if config.checkpoint_path:
        config.model_output_dir = os.path.dirname(config.checkpoint_path)
    if not config.checkpoint_path:
        # Not trying to resume from a checkpoint
        pass
    elif not os.path.isfile(config.checkpoint_path):
        # Looks like we're trying to resume from the checkpoint that this job
        # will itself create. Let's assume this is to let the job resume upon
        # preemption, and it just hasn't been preempted yet.
        print(f"Skipping premature resumption from preemption: no checkpoint file found at '{config.checkpoint_path}'")
    else:
        print(f"Loading resumption checkpoint '{config.checkpoint_path}'", flush=True)
        # Map model parameters to be load to the specified gpu.
        try:
            checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=False)
        except TypeError:  # torch < 2.0 has no weights_only kwarg
            checkpoint = torch.load(config.checkpoint_path, map_location=device)

    if checkpoint is None:
        # Our epochs go from 1 to n_epoch, inclusive
        start_epoch = 1
    else:
        # Continue from where we left off
        start_epoch = checkpoint["epoch"] + 1
        if config.seed is not None:
            # Make sure we don't get the same behaviour as we did on the
            # first epoch repeated on this resumed epoch.
            utils.set_rng_seeds_fixed(config.seed + start_epoch, all_gpu=False)

    # DATASET =================================================================

    # The ConvNova family predicts over a 5-symbol nucleotide alphabet, the
    # transformer over 4**k k-mers. Mixing them produces target ids far outside
    # the logit range, which surfaces as an opaque device-side assert inside
    # nll_loss rather than a usable error message.
    _arch = config.arch.lower()
    if _arch == "transformer" and config.tokenizer == "nucleotide":
        raise ValueError("--arch transformer expects --tokenizer kmer (or bpe), not nucleotide.")
    if _arch != "transformer" and config.tokenizer != "nucleotide":
        raise ValueError(
            f"--arch {config.arch} is a ConvNova-family model and expects "
            f"--tokenizer nucleotide, not '{config.tokenizer}'."
        )

    if getattr(config, "objective", "mlm") == "mae" and _arch == "transformer":
        raise ValueError(
            "--objective mae is implemented for the convnova_* architectures only. "
            "For an MAE transformer, use the BarcodeMAE repository."
        )

    if config.dataset_name not in ["CANADA-1.5M", "BIOSCAN-5M"]:
        raise NotImplementedError(f"Dataset {config.dataset_name} not supported.")

    if config.data_dir is None:
        config.data_dir = os.path.join(get_project_root(), "data")

    dataset_args = {
        "k_mer": config.k_mer,
        "stride": config.stride,
        "max_len": config.max_len,
        "tokenizer": config.tokenizer,
        "tokenize_n_nucleotide": config.tokenize_n_nucleotide,
        "dataset_format": config.dataset_name,
    }

    dataset_train = DNADataset(
        file_path=os.path.join(config.data_dir, "pre_training.csv"),
        randomize_offset=True,
        **dataset_args,
    )
    dataset_val = DNADataset(
        file_path=os.path.join(config.data_dir, "supervised_train.csv"),
        randomize_offset=False,
        **dataset_args,
    )
    eval_set = "Val"

    # Small-scale proxy runs ---------------------------------------------------
    # --subsample N pretrains on a fixed random N-sequence subset of
    # pre_training.csv, chosen with --subsample-seed so every arm of a
    # comparison sees exactly the same sequences. Everything else -- the
    # validation set, both evaluation splits, and every printed metric -- is
    # untouched, so a proxy run is directly comparable to another proxy run.
    n_sub = int(getattr(config, "subsample", 0) or 0)
    if n_sub > 0 and n_sub < len(dataset_train):
        g = torch.Generator().manual_seed(int(getattr(config, "subsample_seed", 0)))
        idx = torch.randperm(len(dataset_train), generator=g)[:n_sub].tolist()
        dataset_train = _AttrSubset(dataset_train, idx)
        if config.global_rank == 0:
            print(
                f"Subsampled pre_training.csv to {n_sub:,} sequences "
                f"(seed {getattr(config, 'subsample_seed', 0)})",
                flush=True,
            )

    # Dataloader --------------------------------------------------------------
    dl_train_kwargs = {
        "batch_size": config.batch_size_per_gpu,
        "drop_last": True,
        "sampler": None,
        "shuffle": True,
        "worker_init_fn": utils.worker_seed_fn,
    }
    dl_val_kwargs = {
        "batch_size": config.batch_size_per_gpu,
        "drop_last": False,
        "sampler": None,
        "shuffle": False,
        "worker_init_fn": utils.worker_seed_fn,
    }
    if config.cpu_workers is None:
        # --cpu-workers is PER PROCESS. The old default gave every rank all the
        # CPUs, so on a 4-vCPU Kaggle box with 2 GPUs that was 8 workers plus 2
        # trainers fighting for 4 cores -- and 8 forked copies of the dataset
        # list, which is what gets a BIOSCAN-5M run OOM-killed. Split them.
        config.cpu_workers = max(1, utils.get_num_cpu_available() // max(1, config.world_size))
    if use_cuda:
        cuda_kwargs = {"num_workers": config.cpu_workers, "pin_memory": True}
        dl_train_kwargs.update(cuda_kwargs)
        dl_val_kwargs.update(cuda_kwargs)
        if config.cpu_workers > 0:
            # Only the training loader keeps its workers alive between epochs;
            # the validation loader runs once per epoch and should free its
            # worker processes (and their dataset copies) when it is done.
            dl_train_kwargs["persistent_workers"] = True
    print(f"DataLoader workers per process: {config.cpu_workers}", flush=True)

    if config.distributed:
        # The DistributedSampler breaks up the dataset across the GPUs
        dl_train_kwargs["sampler"] = DistributedSampler(
            dataset_train,
            shuffle=True,
            seed=config.seed if config.seed is not None else 0,
            drop_last=False,
        )
        dl_train_kwargs["shuffle"] = None
        dl_val_kwargs["sampler"] = DistributedSampler(
            dataset_val,
            shuffle=False,
            drop_last=False,
        )
        dl_val_kwargs["shuffle"] = None

    dataloader_train = torch.utils.data.DataLoader(dataset_train, **dl_train_kwargs)
    dataloader_val = torch.utils.data.DataLoader(dataset_val, **dl_val_kwargs)

    # MODEL ===================================================================
    model, model_metadata = build_model(
        config=config,
        dataset=dataset_train,
    )

    # Keep compatibility with the existing checkpoint saving code
    bert_config = model_metadata.get("bert_config", None)
    arch_config = model_metadata.get("arch_config", None)

    # Sequence-level objective ------------------------------------------------
    # The projector (expander) is used only during pretraining; kNN and ZSC read
    # the plain pooled embedding. See barcodebert/objectives.py.
    projector = None
    if getattr(config, "seq_loss", "none") != "none":
        if not hasattr(model, "pool"):
            raise ValueError(
                f"--seq-loss requires an architecture with a pooling head; "
                f"'{config.arch}' has none. Use a convnova_* architecture."
            )
        projector = Projector(
            in_dim=model.embedding_dim,
            hidden_dim=config.proj_hidden_dim,
            out_dim=config.proj_out_dim,
            n_layers=config.proj_layers,
        )

    # Configure model for distributed training --------------------------------
    print("\nModel architecture:")
    print(model, flush=True)
    print()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture .............. {config.arch}")
    if hasattr(model, "config"):
        print(f"Pooling head .............. {getattr(model.config, 'pool', 'n/a')}")
        print(f"Global context ............ {getattr(model.config, 'global_context', 'n/a')}")
    print(f"Token feature width ....... {getattr(model, 'hidden_size', 'n/a')}")
    print(f"Sequence embedding width .. {getattr(model, 'embedding_dim', 'n/a')}")
    print(f"Total parameters .......... {n_params:,}")
    if getattr(config, "objective", "mlm") == "mae" and config.arch != "transformer":
        print(f"Objective ................. mae (decoder {config.decoder_layers} x {config.decoder_kind})")
        _dec = getattr(model, "decoder", None)
        if _dec is not None:
            print(f"Decoder parameters ........ {sum(p.numel() for p in _dec.parameters()):,}")
    else:
        print("Objective ................. mlm")
    print(
        f"Masking ................... {getattr(config, 'mask_mode', 'iid')}"
        + (
            f" (span {config.mask_mean_span})"
            if getattr(config, "mask_mode", "iid") == "span"
            else ""
        )
        + f" @ ratio {config.mask_ratio}"
    )
    if projector is not None:
        print(f"Sequence objective ........ {config.seq_loss} (weight {config.seq_loss_weight})")
        print(f"Projector parameters ...... {sum(p.numel() for p in projector.parameters()):,}")
    print(flush=True)

    # Keep handles on the bare modules. Checkpoints are written from these, so a
    # checkpoint trained on 2 GPUs has no "module." prefix and resumes (or
    # evaluates) identically on 1 GPU, and vice versa.
    model = model.to(device)
    raw_model = model
    if projector is not None:
        projector = projector.to(device)
    raw_projector = projector

    # Probe once, with a tiny random batch shaped like the real ones, whether any
    # parameter is unused for this configuration. find_unused_parameters=True costs a full
    # autograd-graph traversal on EVERY step, so it is switched on only when it
    # is actually needed (e.g. --pool gem --global-context none --seq-loss none,
    # where the pooling head gets no gradient and DDP would otherwise hang).
    find_unused = False
    if config.distributed:
        if config.ddp_find_unused == "on":
            find_unused = True
        elif config.ddp_find_unused == "auto":
            unused = _unused_parameter_names(config, raw_model, raw_projector, device)
            # All ranks must agree, or one rank's reducer waits for a bucket the
            # other never sends. The probe is deterministic, but make it certain.
            flag = torch.tensor([1 if unused else 0], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            find_unused = bool(flag.item())
            if unused:
                print(f"Parameters with no gradient in this configuration: {unused[:8]}"
                      + (" ..." if len(unused) > 8 else ""), flush=True)

    if not use_cuda:
        print("Using CPU (this will be slow)", flush=True)

    if config.distributed:
        ddp_kwargs = {"find_unused_parameters": find_unused}
        if use_cuda:
            ddp_kwargs.update(device_ids=[config.local_rank], output_device=config.local_rank)
        # Every rank builds the model from the same seed, but DDP broadcasts
        # rank 0's weights at construction anyway, so they start identical.
        model = nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
        if projector is not None:
            # The expander has BatchNorm; synchronise its statistics across GPUs
            # so the VICReg variance term sees the whole global batch.
            projector = nn.SyncBatchNorm.convert_sync_batchnorm(projector) if use_cuda else projector
            raw_projector = projector
            projector = nn.parallel.DistributedDataParallel(projector, **ddp_kwargs)
        print(f"DDP find_unused_parameters  {find_unused}", flush=True)

    # OPTIMIZATION ============================================================
    # Optimizer ---------------------------------------------------------------
    # Set up the optimizer

    # Bigger batch sizes mean better estimates of the gradient, so we can use a
    # bigger learning rate. See https://arxiv.org/abs/1706.02677
    # Hence we scale the learning rate linearly with the total batch size.
    config.lr = config.lr_relative * config.batch_size / BASE_BATCH_SIZE

    # Fetch the constructor of the appropriate optimizer from torch.optim
    trainable_params = list(model.parameters())
    if projector is not None:
        trainable_params += list(projector.parameters())
    optimizer = getattr(torch.optim, config.optimizer)(
        trainable_params, lr=config.lr, weight_decay=config.weight_decay
    )

    # Mixed precision ---------------------------------------------------------
    # `--amp none` (the default) reproduces the original fp32 training exactly.
    if config.amp == "auto":
        config.amp = ("bf16" if utils.native_bf16_supported() else "fp16") if use_cuda else "none"
    amp_dtype = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[config.amp]
    if amp_dtype is torch.bfloat16 and use_cuda and not utils.native_bf16_supported():
        # torch.cuda.is_bf16_supported() returns True on a T4 in recent PyTorch
        # because bf16 can be *emulated* there -- several times slower than
        # fp32. Only Ampere (compute capability >= 8.0) has native bf16.
        print(
            f"bf16 is not natively supported on {torch.cuda.get_device_name()} "
            f"(compute capability {torch.cuda.get_device_capability()}); falling back to fp16."
        )
        amp_dtype = torch.float16
        config.amp = "fp16"
    if not use_cuda and amp_dtype is not None:
        print("Mixed precision is disabled on CPU.")
        amp_dtype = None
        config.amp = "none"
    # A GradScaler is needed only for fp16; bf16 has fp32's dynamic range.
    # torch.amp.GradScaler exists from 2.4; fall back for older installs.
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda" if use_cuda else "cpu", enabled=(amp_dtype is torch.float16))
    else:  # pragma: no cover - torch < 2.4
        scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype is torch.float16))
    print(f"Mixed precision ........... {config.amp}", flush=True)

    # Scheduler ---------------------------------------------------------------
    # Set up the learning rate scheduler
    if config.scheduler.lower() == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            [p["lr"] for p in optimizer.param_groups],
            epochs=config.epochs,
            steps_per_epoch=len(dataloader_train),
        )
    else:
        raise NotImplementedError(f"Scheduler {config.scheduler} not supported.")

    # Loss function -----------------------------------------------------------
    # Set up loss function
    criterion = nn.CrossEntropyLoss()

    distance_table = None

    # Mask schedule -----------------------------------------------------------
    # Constant masking rate (configurable)
    mask_ratios = [config.mask_ratio for _ in range(config.epochs + 1)]

    # LOGGING =================================================================
    # Setup logging and saving

    # If we're using wandb, initialize the run, or resume it if the job was preempted.
    if config.log_wandb and config.global_rank == 0:
        wandb_run_name = config.run_name
        if wandb_run_name is not None and config.run_id is not None:
            wandb_run_name = f"{wandb_run_name}__{config.run_id}"
        EXCLUDED_WANDB_CONFIG_KEYS = [
            "log_wandb",
            "wandb_entity",
            "wandb_project",
            "global_rank",
            "local_rank",
            "run_name",
            "run_id",
            "model_output_dir",
        ]
        wandb.init(
            name=wandb_run_name,
            id=config.run_id,
            resume="allow",
            group=config.run_id,
            entity=config.wandb_entity,
            project=config.wandb_project,
            config=wandb.helper.parse_config(config, exclude=EXCLUDED_WANDB_CONFIG_KEYS),
            job_type="pretrain",
            tags=["pretrain"],
        )
        # If a run_id was not supplied at the command prompt, wandb will
        # generate a name. Let's use that as the run_name.
        if config.run_name is None:
            config.run_name = wandb.run.name
        if config.run_id is None:
            config.run_id = wandb.run.id

    # If we still don't have a run name, generate one from the current time.
    if config.run_name is None:
        config.run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if config.run_id is None:
        config.run_id = utils.generate_id()
    if config.distributed:
        # Each rank generated its own timestamp and random id above. Use rank
        # 0's everywhere, otherwise every rank computes a different output
        # directory (and non-zero ranks litter the models dir with empty ones).
        names = [config.run_name, config.run_id]
        dist.broadcast_object_list(names, src=0)
        config.run_name, config.run_id = names

    # If no checkpoint path was supplied, automatically determine the path to
    # which we will save the model checkpoint.
    if not config.checkpoint_path and config.models_dir:
        config.model_output_dir = os.path.join(
            config.models_dir,
            config.dataset_name,
            f"{config.run_name}__{config.run_id}",
        )
        config.checkpoint_path = os.path.join(config.model_output_dir, "checkpoint_pretraining.pt")
        if config.log_wandb and config.global_rank == 0:
            wandb.config.update({"checkpoint_path": config.checkpoint_path}, allow_val_change=True)

    # For consistency with finetune, linearprobe and kNN jobs, record the
    # pretrained_run_name and pretrained_run_id.
    if config.log_wandb and config.global_rank == 0:
        wandb.config.update({"pretrained_run_name": config.run_name, "pretrained_run_id": config.run_id})

    if config.checkpoint_path is None:
        print("Model will not be saved.")
    else:
        if config.global_rank == 0:
            os.makedirs(config.model_output_dir, exist_ok=True)
            setup_logger(
                os.path.join(
                    config.model_output_dir,
                    "training_log.txt"
                )
            )

        print(f"Model will be saved to '{config.checkpoint_path}'")

    if config.global_rank == 0:

        print("=" * 80)
        print(f"Training session started: {datetime.now()}")
        print("=" * 80)
        print()

    # RESUME ==================================================================
    # Now that everything is set up, we can load the state of the model,
    # optimizer, and scheduler from a checkpoint, if supplied.

    # Initialize step related variables as if we're starting from scratch.
    # Their values will be overridden by the checkpoint if we're resuming.
    total_step = 0
    n_samples_seen = 0

    best_stats = {"max_accuracy": 0, "best_epoch": 0}

    if checkpoint is not None:
        print(f"Loading state from checkpoint (epoch {checkpoint['epoch']})")
        total_step = checkpoint["total_step"]
        n_samples_seen = checkpoint["n_samples_seen"]
        # Strip any "module." prefix so checkpoints written by the old code
        # (which saved the DDP wrapper) still resume, on any number of GPUs.
        raw_model.load_state_dict(utils.remove_extra_pre_fix(checkpoint["model"]))
        if raw_projector is not None and checkpoint.get("projector") is not None:
            raw_projector.load_state_dict(utils.remove_extra_pre_fix(checkpoint["projector"]))
        if checkpoint.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        saved_total = checkpoint["scheduler"].get("total_steps")
        if saved_total is not None and saved_total != getattr(scheduler, "total_steps", saved_total):
            prev = checkpoint.get("config")
            raise ValueError(
                "Cannot resume: the OneCycle schedule in the checkpoint has "
                f"{saved_total} total steps, this run would have {scheduler.total_steps}. "
                "The step count is epochs x (dataset / GLOBAL batch), so resume with the same "
                "--epochs and the same global batch (= --batch-size x number of GPUs). "
                + (
                    f"The checkpoint was trained with --epochs {prev.epochs}, --batch-size "
                    f"{prev.batch_size_per_gpu} on {getattr(prev, 'world_size', 1)} process(es); "
                    f"this run is --epochs {config.epochs}, --batch-size {config.batch_size_per_gpu} "
                    f"on {config.world_size}."
                    if prev is not None and hasattr(prev, "epochs")
                    else ""
                )
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_stats["max_accuracy"] = checkpoint.get("max_accuracy", 0)
        best_stats["best_epoch"] = checkpoint.get("best_epoch", 0)

    # TRAIN ===================================================================
    print()
    print("Configuration:")
    print()
    print(config, flush=True)
    print()

    # Ensure modules are on the correct device
    model = model.to(device)

    timing_stats = {}
    t_end_epoch = time.time()
    for epoch in range(start_epoch, config.epochs + 1):
        t_start_epoch = time.time()
        if config.seed is not None:
            # If the job is resumed from preemption, our RNG state is currently set the
            # same as it was at the start of the first epoch, not where it was when we
            # stopped training. This is not good as it means jobs which are resumed
            # don't do the same thing as they would be if they'd run uninterrupted
            # (making preempted jobs non-reproducible).
            # To address this, we reset the seed at the start of every epoch. Since jobs
            # can only save at the end of and resume at the start of an epoch, this
            # makes the training process reproducible. But we shouldn't use the same
            # RNG state for each epoch - instead we use the original seed to define the
            # series of seeds that we will use at the start of each epoch.
            epoch_seed = utils.determine_epoch_seed(config.seed, epoch=epoch)
            # We want each GPU to have a different seed to the others to avoid
            # correlated randomness between the workers on the same batch.
            # We offset the seed for this epoch by the GPU rank, so every GPU will get a
            # unique seed for the epoch. This means the job is only precisely
            # reproducible if it is rerun with the same number of GPUs (and the same
            # number of CPU workers for the dataloader).
            utils.set_rng_seeds_fixed(epoch_seed + config.global_rank, all_gpu=False)
            if isinstance(getattr(dataloader_train, "generator", None), torch.Generator):
                # Finesse the dataloader's RNG state, if it is not using the global state.
                dataloader_train.generator.manual_seed(epoch_seed + config.global_rank)
            if isinstance(getattr(dataloader_train.sampler, "generator", None), torch.Generator):
                # Finesse the sampler's RNG state, if it is not using the global RNG state.
                dataloader_train.sampler.generator.manual_seed(config.seed + epoch + 10000 * config.global_rank)

        if hasattr(dataloader_train.sampler, "set_epoch"):
            # Handling for DistributedSampler.
            # Set the epoch for the sampler so that it can shuffle the data
            # differently for each epoch, but synchronized across all GPUs.
            dataloader_train.sampler.set_epoch(epoch)

        # Train ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Note the number of samples seen before this epoch started, so we can
        # calculate the number of samples seen in this epoch.
        n_samples_seen_before = n_samples_seen
        # Run one epoch of training
        train_stats, total_step, n_samples_seen = train_one_epoch(
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            dataloader=dataloader_train,
            projector=projector,
            scaler=scaler,
            amp_dtype=amp_dtype,
            mask_ratio=mask_ratios[epoch - 1],
            device=device,
            epoch=epoch,
            n_epoch=config.epochs,
            total_step=total_step,
            n_samples_seen=n_samples_seen,
            distance_table=distance_table,
            n_special_tokens=len(dataset_train.special_tokens),
        )
        t_end_train = time.time()

        timing_stats["train"] = t_end_train - t_start_epoch
        n_epoch_samples = n_samples_seen - n_samples_seen_before
        train_stats["throughput"] = n_epoch_samples / timing_stats["train"]

        print(f"Pretraining epoch {epoch}/{config.epochs} summary:")
        print(f"  Steps ..............{len(dataloader_train):8d}")
        print(f"  Samples ............{n_epoch_samples:8d}")
        if timing_stats["train"] > 172800:
            print(f"  Duration ...........{timing_stats['train']/86400:11.2f} days")
        elif timing_stats["train"] > 5400:
            print(f"  Duration ...........{timing_stats['train']/3600:11.2f} hours")
        elif timing_stats["train"] > 120:
            print(f"  Duration ...........{timing_stats['train']/60:11.2f} minutes")
        else:
            print(f"  Duration ...........{timing_stats['train']:11.2f} seconds")
        print(f"  Throughput .........{train_stats['throughput']:11.2f} samples/sec")
        print(f"  Loss ...............{train_stats['loss']:14.5f}")
        print(f"  Accuracy ...........{train_stats['accuracy']:11.2f} %")
        print(flush=True)

        # Validate ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Evaluate on validation set
        t_start_val = time.time()

        eval_stats = evaluate(
            config=config,
            model=model,
            criterion=criterion,
            dataloader=dataloader_val,
            mask_ratio=mask_ratios[epoch - 1],
            device=device,
            distance_table=distance_table,
            n_special_tokens=len(dataset_val.special_tokens),
            amp_dtype=amp_dtype,
        )
        t_end_val = time.time()
        timing_stats["val"] = t_end_val - t_start_val
        eval_stats["throughput"] = len(dataloader_val.dataset) / timing_stats["val"]

        # Check if this is the new best model
        if eval_stats["accuracy"] >= best_stats["max_accuracy"]:
            best_stats["max_accuracy"] = eval_stats["accuracy"]
            best_stats["best_epoch"] = epoch

        print(f"Evaluating epoch {epoch}/{config.epochs} summary:")
        if timing_stats["val"] > 172800:
            print(f"  Duration ...........{timing_stats['val']/86400:11.2f} days")
        elif timing_stats["val"] > 5400:
            print(f"  Duration ...........{timing_stats['val']/3600:11.2f} hours")
        elif timing_stats["val"] > 120:
            print(f"  Duration ...........{timing_stats['val']/60:11.2f} minutes")
        else:
            print(f"  Duration ...........{timing_stats['val']:11.2f} seconds")
        print(f"  Throughput .........{eval_stats['throughput']:11.2f} samples/sec")
        print(f"  Loss ...............{eval_stats['loss']:14.5f}")
        print(f"  Accuracy ...........{eval_stats['accuracy']:11.2f} %")

        # Save model ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        t_start_save = time.time()
        if config.model_output_dir and (not config.distributed or config.global_rank == 0):
            safe_save_model(
                {
                    "model": raw_model,
                    "optimizer": optimizer,
                    "scheduler": scheduler,
                },
                config.checkpoint_path,
                config=config,
                epoch=epoch,
                total_step=total_step,
                n_samples_seen=n_samples_seen,
                bert_config=bert_config.to_dict() if bert_config is not None else None,
                arch=config.arch.lower(),
                arch_config=arch_config,
                projector=None if raw_projector is None else raw_projector.state_dict(),
                scaler=scaler.state_dict() if scaler.is_enabled() else None,
                **best_stats,
            )
            if config.save_best_model and best_stats["best_epoch"] == epoch:
                ckpt_path_best = os.path.join(config.model_output_dir, "best_pretraining.pt")
                print(f"Copying model to {ckpt_path_best}")
                shutil.copyfile(config.checkpoint_path, ckpt_path_best)

        if config.distributed:
            # Hold the other ranks here while rank 0 writes the checkpoint, so
            # a slow write (e.g. to /kaggle/working or a mounted Drive) cannot
            # run into the collective timeout at the start of the next epoch.
            utils.barrier(use_cuda, config.local_rank)

        t_end_save = time.time()
        timing_stats["saving"] = t_end_save - t_start_save

        # Log to wandb ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Overall time won't include uploading to wandb, but there's nothing
        # we can do about that.
        timing_stats["overall"] = time.time() - t_end_epoch
        t_end_epoch = time.time()

        # Send training and eval stats for this epoch to wandb
        if config.log_wandb and config.global_rank == 0:
            wandb.log(
                {
                    "Pretraining/stepwise/epoch": epoch,
                    "Pretraining/stepwise/epoch_progress": epoch,
                    "Pretraining/stepwise/n_samples_seen": n_samples_seen,
                    "Pretraining/epochwise/epoch": epoch,
                    **{f"Pretraining/epochwise/Train/{k}": v for k, v in train_stats.items()},
                    **{f"Pretraining/epochwise/{eval_set}/{k}": v for k, v in eval_stats.items()},
                    **{f"Pretraining/epochwise/duration/{k}": v for k, v in timing_stats.items()},
                },
                step=total_step,
            )
            # Record the wandb time as contributing to the next epoch
            timing_stats = {"wandb": time.time() - t_end_epoch}
        else:
            # Reset timing stats
            timing_stats = {}
        # Print with flush=True forces the output buffer to be printed immediately
        print(flush=True)

    if start_epoch > config.epochs:
        print("Pretraining already completed!")
    else:
        print(f"Pretraining complete! (Trained epochs {start_epoch} to {config.epochs})")
    print(
        f"Best {eval_set} accuracy was {best_stats['max_accuracy']:.2f}%,"
        f" seen at the end of epoch {best_stats['best_epoch']}",
        flush=True,
    )

    if config.distributed and dist.is_initialized():
        utils.barrier(use_cuda, config.local_rank)
        dist.destroy_process_group()


class _AttrSubset(torch.utils.data.Subset):
    """A Subset that still looks like the dataset it wraps.

    ``build_model`` reads ``dataset.vocab_size`` and the training loop reads
    ``dataset.special_tokens``; a plain ``torch.utils.data.Subset`` has neither.
    Forwarding unknown attributes to the base dataset keeps ``--subsample`` a
    purely additive change.
    """

    def __getattr__(self, name):
        # Only reached when normal attribute lookup fails.
        #
        # The guard is not optional. During unpickling (a DataLoader with
        # num_workers > 0 under the spawn start method, or any deepcopy) the
        # instance exists with an empty __dict__ and pickle probes it for
        # __setstate__ / __deepcopy__. Without this, that probe would look up
        # `self.dataset`, which is also absent, which would re-enter here --
        # RecursionError, which pickle does not swallow, and every worker dies
        # before the first batch.
        if name.startswith("__") or name == "dataset":
            raise AttributeError(name)
        return getattr(self.__dict__["dataset"], name)


def _unused_parameter_names(config, model, projector, device):
    r"""
    Names of trainable parameters that receive no gradient in this config.

    Runs one tiny fp32 forward/backward that mirrors the training step (same
    objective, same number of views, same sequence loss) on a random 2-sequence
    batch, then clears the gradients again. Used to decide whether DDP needs
    ``find_unused_parameters=True``: needed for correctness when something is
    unused (otherwise the reducer hangs waiting for that gradient), but it
    traverses the autograd graph on every step, so it is left off when it is
    not needed.
    """
    arch = config.arch.lower()
    if arch == "transformer":
        # Not probed; keep the historical (safe) behaviour for BERT.
        return ["<transformer: not probed>"]

    was_training = model.training
    model.train()
    if projector is not None:
        projector.train()
    try:
        L = int(config.max_len)
        g = torch.Generator(device="cpu").manual_seed(0)
        seqs = torch.randint(0, 4, (2, L), generator=g).to(device)
        att = torch.ones(2, L, dtype=torch.int32, device=device)
        n_views = 2 if projector is not None else 1
        views, masks = [], []
        for _ in range(n_views):
            m = draw_mask(
                (2, L), max(float(config.mask_ratio), 0.15), eligible=att.bool(),
                mode=getattr(config, "mask_mode", "iid"),
                mean_span=getattr(config, "mask_mean_span", 8), device=device,
            )
            m[:, 0] = True  # guarantee at least one loss position per row
            v = seqs.clone()
            v[m] = 4
            views.append(v)
            masks.append(m)
        use_mae = getattr(config, "objective", "mlm") == "mae"
        extra = {"mask_positions": torch.cat(masks, 0)} if use_mae else {}
        extra["detach_pooled"] = projector is None
        out = model(torch.cat(views, 0), attention_mask=att.repeat(n_views, 1), **extra)
        logits = out.logits.float().split(2, dim=0)
        loss = sum(
            F.cross_entropy(lg.reshape(-1, 5)[m.reshape(-1)], seqs.reshape(-1)[m.reshape(-1)])
            for lg, m in zip(logits, masks)
        )
        if projector is not None:
            z = projector(out.pooled.float())
            z_a, z_b = z.chunk(2, dim=0)
            seq_loss_value, _ = sequence_loss(config.seq_loss, z_a, z_b, config)
            loss = loss + config.seq_loss_weight * seq_loss_value
        loss.backward()
        modules = [("", model)] + ([("projector.", projector)] if projector is not None else [])
        unused = [
            prefix + name
            for prefix, mod in modules
            for name, p in mod.named_parameters()
            if p.requires_grad and p.grad is None
        ]
    finally:
        for mod in (model, projector):
            if mod is not None:
                mod.zero_grad(set_to_none=True)
        if hasattr(model, "_cached_layers"):
            model._cached_layers = None
        model.train(was_training)
    return unused


def train_one_epoch(
    config,
    model,
    optimizer,
    scheduler,
    criterion,
    dataloader,
    projector=None,
    scaler=None,
    amp_dtype=None,
    mask_ratio=0.5,
    device="cuda",
    epoch=1,
    n_epoch=None,
    total_step=0,
    n_samples_seen=0,
    distance_table=None,
    n_special_tokens=2,
):
    r"""
    Train the encoder and classifier for one epoch.

    Returns
    -------
    results: dict
        A dictionary containing the training performance for this epoch.
    total_step : int
        The total number of steps taken after this epoch.
    n_samples_seen : int
        The total number of samples seen after this epoch.
    """
    # Put the model in train mode
    model.train()

    if config.log_wandb:
        # Lazy import of wandb, since logging to wandb is optional
        import wandb

    loss_epoch = 0
    acc_epoch = 0
    acc_kpt_epoch = 0
    acc_all_epoch = 0
    mlm_loss_epoch = 0
    seq_loss_epoch = 0
    use_amp = amp_dtype is not None
    if projector is not None:
        projector.train()

    if config.print_interval is None:
        # Default to printing to console every time we log to wandb
        config.print_interval = config.log_interval

    t_end_batch = time.time()
    t_start_wandb = t_end_wandb = None
    for batch_idx, (sequences, y_true, att_mask) in enumerate(dataloader):
        t_start_batch = time.time()
        batch_size_this_gpu = sequences.shape[0]

        # Move training inputs and targets to the GPU
        sequences = sequences.to(device)
        att_mask = att_mask.to(device)

        # Build the masking on the fly ----------------------------------------

        arch = config.arch.lower()
        is_conv = arch != "transformer"

        # Positions that are eligible to be masked and to contribute to the loss.
        if is_conv:
            # Nucleotide tokenizer: every real base is eligible, and padding is
            # identified by the attention mask rather than by a token id.
            special_tokens_mask = att_mask.bool()
        else:
            special_tokens_mask = sequences > (n_special_tokens - 1)
            if config.tokenize_n_nucleotide:
                # Exclude k-mers containing N
                special_tokens_mask &= sequences < (n_special_tokens + 4**config.k_mer - 1)

        special_tokens_mask = special_tokens_mask.to(device)

        # Masked view of the batch. `mask_token` is N (=4) for the nucleotide
        # vocabulary and [MASK] (=0) for the k-mer vocabulary.
        mask_token = 4 if is_conv else 0

        mask_mode = getattr(config, "mask_mode", "iid")

        def draw_masked_view():
            """Draw one independently masked view of this batch."""
            view = sequences.clone()
            maskout = draw_mask(
                tuple(view.shape),
                mask_ratio,
                eligible=special_tokens_mask,
                mode=mask_mode,
                mean_span=getattr(config, "mask_mean_span", 8),
                device=device,
            )
            view[maskout] = mask_token
            return view, maskout

        # A sequence-level objective needs two views of the same batch; MLM alone
        # needs one. See barcodebert/objectives.py.
        n_views = 2 if projector is not None else 1
        views, view_maskouts = zip(*(draw_masked_view() for _ in range(n_views)))
        views, view_maskouts = list(views), list(view_maskouts)
        # The logging and accuracy bookkeeping below reports the first view,
        # exactly as the single-view code did.
        masked_input, input_maskout = views[0], view_maskouts[0]

        # Forward pass --------------------------------------------------------
        t_start_forward = time.time()
        # N.B. To accurately time steps on GPU we need to use torch.cuda.Event
        ct_forward = _timing_event()
        # Targets --------------------------------------------------------------
        if arch == "transformer":
            targets = sequences - n_special_tokens * (sequences > (n_special_tokens - 1))
            n_classes = 4**config.k_mer
            # The transformer predicts at every non-special position.
            loss_positions = [special_tokens_mask] * n_views
        else:
            # NucleotideTokenizer: A=0 C=1 G=2 T=3 N=4
            targets = sequences
            n_classes = 5
            # ConvNova predicts only at the positions it had masked out, and the
            # two views mask different positions, so each view has its own set.
            loss_positions = view_maskouts

        # Forward pass and loss ------------------------------------------------
        _amp_device = "cuda" if str(device).startswith("cuda") else "cpu"
        with torch.autocast(
            device_type=_amp_device, dtype=amp_dtype if use_amp else torch.float16, enabled=use_amp
        ):
            # Under --objective mae the model is told which positions are
            # hidden (extra input channel) instead of having to infer it from
            # the mask symbol. Under mlm this stays None and the forward call is
            # byte-for-byte the one that was there before.
            use_mae = getattr(config, "objective", "mlm") == "mae" and arch != "transformer"
            if n_views == 1:
                extra = {"mask_positions": view_maskouts[0]} if use_mae else {}
                if arch != "transformer":
                    # Nothing reads `pooled` without a sequence loss; see
                    # ConvNovaHybrid.forward for why DDP needs it detached.
                    extra["detach_pooled"] = True
                model_out = model(views[0], attention_mask=att_mask, **extra)
                logits_views = [model_out.logits]
                pooled_views = [getattr(model_out, "pooled", None)]
            else:
                # One concatenated forward instead of two separate calls: half
                # the kernel-launch overhead, better occupancy, and one less
                # thing for DistributedDataParallel to coordinate.
                extra = (
                    {"mask_positions": torch.cat(view_maskouts, dim=0)} if use_mae else {}
                )
                model_out = model(
                    torch.cat(views, dim=0),
                    attention_mask=att_mask.repeat(n_views, 1),
                    **extra,
                )
                bsz = views[0].shape[0]
                logits_views = list(model_out.logits.split(bsz, dim=0))
                pooled = getattr(model_out, "pooled", None)
                pooled_views = (
                    list(pooled.split(bsz, dim=0)) if pooled is not None else [None] * n_views
                )

            # MLM loss, averaged over the views, so adding the sequence-level
            # term does not dilute the token-level signal -- it doubles it.
            mlm_loss = sum(
                criterion(
                    lg.reshape(-1, n_classes)[pos.reshape(-1)],
                    targets.reshape(-1)[pos.reshape(-1)],
                )
                for lg, pos in zip(logits_views, loss_positions)
            ) / len(logits_views)

            if projector is not None:
                # Both views go through the projector in ONE call. Two calls
                # would be two DDP forwards before a single backward, and would
                # give the expander's BatchNorm two different half-batches.
                z_both = projector(torch.cat(pooled_views, dim=0))
                z_a, z_b = z_both.chunk(2, dim=0)
                seq_loss_value, seq_parts = sequence_loss(config.seq_loss, z_a, z_b, config)
                loss = mlm_loss + config.seq_loss_weight * seq_loss_value
            else:
                seq_loss_value = mlm_loss.new_zeros(())
                seq_parts = {}
                loss = mlm_loss

        # `out` keeps the accuracy/debug bookkeeping below working unchanged; it
        # reports the first view, as the original single-view code did.
        out = SimpleNamespace(logits=logits_views[0])

        # Backward pass -------------------------------------------------------
        # Reset gradients
        optimizer.zero_grad(set_to_none=True)
        # Now the backward pass
        ct_backward = _timing_event()
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Update --------------------------------------------------------------
        # Use our optimizer to update the model parameters
        ct_optimizer = _timing_event()
        if config.max_grad_norm and config.max_grad_norm > 0:
            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]], config.max_grad_norm
            )
        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        mlm_loss_epoch += float(mlm_loss.detach())
        seq_loss_epoch += float(seq_loss_value.detach())

        # Step the scheduler each batch
        scheduler.step()

        # Increment training progress counters
        total_step += 1
        batch_size_all = batch_size_this_gpu * config.world_size
        n_samples_seen += batch_size_all

        # Logging -------------------------------------------------------------
        # Log details about training progress
        t_start_logging = time.time()
        ct_logging = _timing_event()

        # Update the total loss for the epoch
        loss_batch = loss.detach().float().clone()
        if config.distributed:
            # Mean over GPUs. all_reduce(SUM)/world rather than reduce(AVG):
            # ReduceOp.AVG exists only for NCCL, so the old call crashed any
            # gloo (CPU) run, and reduce() leaves non-zero ranks with garbage.
            utils.all_reduce_mean_(loss_batch)
        loss_batch = loss_batch.item()
        loss_epoch += loss_batch

        with torch.no_grad():
            x_pred = torch.argmax(out.logits, dim=-1)

        if epoch <= 1 and batch_idx == 0:
            # Debugging
            print("sequences.shape     =", sequences.shape)
            print("y_true.shape        =", y_true.shape)
            print("input_maskout.shape =", input_maskout.shape)
            print("masked_input.shape  =", masked_input.shape)
            print("targets.shape       =", targets.shape)
            print("x_pred.shape        =", x_pred.shape)
            print("logits.shape        =", out.logits.shape)
            print("loss.shape          =", loss.shape)

        # Compute accuracy
        with torch.no_grad():
            is_correct = x_pred == targets

            acc_all = (
                is_correct[special_tokens_mask].sum()
                / is_correct[special_tokens_mask].numel()
            )

            acc_msk = (
                is_correct[input_maskout & special_tokens_mask].sum()
                / (input_maskout & special_tokens_mask).sum()
            )

            acc_kpt = (
                is_correct[~input_maskout & special_tokens_mask].sum()
                / (~input_maskout & special_tokens_mask).sum()
            )

            if config.distributed:
                # One collective instead of three.
                _accs = torch.stack([acc_all.float(), acc_msk.float(), acc_kpt.float()])
                utils.all_reduce_mean_(_accs)
                acc_all, acc_msk, acc_kpt = _accs.unbind(0)

            acc_all = 100.0 * acc_all.item()
            acc_msk = 100.0 * acc_msk.item()
            acc_kpt = 100.0 * acc_kpt.item()

            acc_epoch += acc_msk
            acc_kpt_epoch += acc_kpt
            acc_all_epoch += acc_all

        # Log to console
        if batch_idx <= 2 or batch_idx % config.print_interval == 0 or batch_idx >= len(dataloader) - 1:
            print(
                f"Train Epoch:{epoch:3d}" + (f"/{n_epoch}" if n_epoch is not None else ""),
                " Step:{:6d}/{}".format(batch_idx + 1, len(dataloader)),
                " Loss:{:8.5f}".format(loss_batch),
                " AccMask:{:6.2f}%".format(acc_msk),
                " AccSeen:{:6.2f}%".format(acc_kpt),
                (" SeqLoss:{:8.4f}".format(float(seq_loss_value.detach())) if projector is not None else ""),
                " LR: {}".format(scheduler.get_last_lr()),
                flush=True,
            )

        # Compute mask ratio actually used
        mask_ratio_actual = (input_maskout.sum() / input_maskout.nelement()).float()
        if config.distributed:
            utils.all_reduce_mean_(mask_ratio_actual)
        mask_ratio_actual = float(mask_ratio_actual)

        # Log to wandb
        if config.log_wandb and config.global_rank == 0 and batch_idx % config.log_interval == 0:
            # Create a log dictionary to send to wandb
            # Epoch progress interpolates smoothly between epochs
            epoch_progress = epoch - 1 + (batch_idx + 1) / len(dataloader)
            # Throughput is the number of samples processed per second
            throughput = batch_size_all / (t_start_logging - t_end_batch)
            log_dict = {
                "Pretraining/stepwise/epoch": epoch,
                "Pretraining/stepwise/epoch_progress": epoch_progress,
                "Pretraining/stepwise/n_samples_seen": n_samples_seen,
                "Pretraining/stepwise/Train/throughput": throughput,
                "Pretraining/stepwise/Train/loss": loss_batch,
                "Pretraining/stepwise/Train/loss_mlm": float(mlm_loss.detach()),
                **(
                    {"Pretraining/stepwise/Train/loss_seq": float(seq_loss_value.detach())}
                    if projector is not None
                    else {}
                ),
                **{f"Pretraining/stepwise/Train/seq_{k}": float(v) for k, v in seq_parts.items()},
                "Pretraining/stepwise/Train/accuracy": acc_msk,
                "Pretraining/stepwise/Train/accuracy_unmasked": acc_kpt,
                "Pretraining/stepwise/Train/accuracy_overall": acc_all,
                "Pretraining/stepwise/Train/mask_ratio": mask_ratio,
                "Pretraining/stepwise/Train/mask_ratio_actual": mask_ratio_actual,
            }
            # Track the learning rate of each parameter group
            for lr_idx in range(len(optimizer.param_groups)):
                if "name" in optimizer.param_groups[lr_idx]:
                    grp_name = optimizer.param_groups[lr_idx]["name"]
                elif len(optimizer.param_groups) == 1:
                    grp_name = ""
                else:
                    grp_name = f"grp{lr_idx}"
                if grp_name != "":
                    grp_name = f"-{grp_name}"
                grp_lr = optimizer.param_groups[lr_idx]["lr"]
                log_dict[f"Pretraining/stepwise/lr{grp_name}"] = grp_lr
            # Synchronize ensures everything has finished running on each GPU
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            # Record how long it took to do each step in the pipeline
            if t_start_wandb is not None:
                # Record how long it took to send to wandb last time
                log_dict["Pretraining/stepwise/duration/wandb"] = t_end_wandb - t_start_wandb
            log_dict["Pretraining/stepwise/duration/dataloader"] = t_start_batch - t_end_batch
            log_dict["Pretraining/stepwise/duration/preamble"] = t_start_forward - t_start_batch
            log_dict["Pretraining/stepwise/duration/forward"] = ct_forward.elapsed_time(ct_backward) / 1000
            log_dict["Pretraining/stepwise/duration/backward"] = ct_backward.elapsed_time(ct_optimizer) / 1000
            log_dict["Pretraining/stepwise/duration/optimizer"] = ct_optimizer.elapsed_time(ct_logging) / 1000
            log_dict["Pretraining/stepwise/duration/overall"] = time.time() - t_end_batch
            t_start_wandb = time.time()
            log_dict["Pretraining/stepwise/duration/logging"] = t_start_wandb - t_start_logging
            # Send to wandb
            wandb.log(log_dict, step=total_step)
            t_end_wandb = time.time()

        # Record the time when we finished this batch
        t_end_batch = time.time()

    results = {
        "loss": loss_epoch / (batch_idx + 1),
        "loss_mlm": mlm_loss_epoch / (batch_idx + 1),
        **({"loss_seq": seq_loss_epoch / (batch_idx + 1)} if projector is not None else {}),
        "accuracy": acc_epoch / (batch_idx + 1),
        "accuracy_unmasked": acc_kpt_epoch / (batch_idx + 1),
        "accuracy_overall": acc_all_epoch / (batch_idx + 1),
    }
    return results, total_step, n_samples_seen


def evaluate(
    config,
    model,
    criterion,
    dataloader,
    mask_ratio=0.5,
    device="cuda",
    distance_table=None,
    n_special_tokens=2,
    amp_dtype=None,
):
    r"""
    Evaluate the encoder on the validation data.

    Returns
    -------
    results: dict
        A dictionary containing the evaluation performance.
    """
    # Put the model in eval mode
    model.eval()

    loss_epoch = 0
    acc_epoch = 0
    acc_kpt_epoch = 0
    acc_all_epoch = 0
    n_samples = 0

    if config.print_interval is None:
        # Default to printing to console every time we log to wandb
        config.print_interval = config.log_interval

    # Set the random seed to be stable for the evaluation
    rng = torch.Generator(device=device).manual_seed(config.global_rank)

    with torch.no_grad():
        for batch_idx, (sequences, _y_true, att_mask) in enumerate(dataloader):
            batch_size_this_gpu = sequences.shape[0]

            # Move training inputs and targets to the GPU
            sequences = sequences.to(device)
            att_mask = att_mask.to(device)

            # Build the masking on the fly ------------------------------------

            arch = config.arch.lower()
            is_conv = arch != "transformer"

            if is_conv:
                # Ignore padded positions during evaluation
                special_tokens_mask = att_mask.bool()
            else:
                special_tokens_mask = sequences > (n_special_tokens - 1)
                if config.tokenize_n_nucleotide:
                    special_tokens_mask &= sequences < (
                        n_special_tokens + 4**config.k_mer - 1
                    )

            special_tokens_mask = special_tokens_mask.to(device)

            masked_input = sequences.clone()
            input_maskout = draw_mask(
                tuple(masked_input.shape),
                mask_ratio,
                eligible=special_tokens_mask,
                mode=getattr(config, "mask_mode", "iid"),
                mean_span=getattr(config, "mask_mean_span", 8),
                device=device,
                generator=rng,
            )

            masked_input[input_maskout] = 4 if is_conv else 0

            # Forward pass ----------------------------------------------------
            _extra = (
                {"mask_positions": input_maskout}
                if getattr(config, "objective", "mlm") == "mae" and arch != "transformer"
                else {}
            )
            with torch.autocast(
                device_type="cuda" if str(device).startswith("cuda") else "cpu",
                dtype=amp_dtype if amp_dtype is not None else torch.float16,
                enabled=amp_dtype is not None,
            ):
                out = model(masked_input, attention_mask=att_mask, **_extra)

            # Targets ----------------------------------------------------------
            if arch == "transformer":
                targets = sequences - n_special_tokens * (sequences > (n_special_tokens - 1))
                n_classes = 4**config.k_mer
                positions = special_tokens_mask
            else:
                # A=0 C=1 G=2 T=3 N=4
                targets = sequences
                n_classes = 5
                # ConvNova is scored only where it was masked, as in training.
                positions = input_maskout

            loss = criterion(
                out.logits.float().reshape(-1, n_classes)[positions.reshape(-1)],
                targets.reshape(-1)[positions.reshape(-1)],
            )

            # Metrics ---------------------------------------------------------
            # Update the total loss for the epoch
            loss_batch = loss * batch_size_this_gpu
            if config.distributed:
                # Fetch results from other GPUs
                dist.reduce(loss_batch, 0, op=dist.ReduceOp.SUM)
            loss_batch = loss_batch.item()
            loss_epoch += loss_batch

            # Compute accuracy
            x_pred = torch.argmax(out.logits, dim=-1)

            is_correct = x_pred == targets

            if is_conv:
                valid = special_tokens_mask
            else:
                # Ignore special tokens for the transformer
                valid = targets > (n_special_tokens - 1)

            acc_all = (
                batch_size_this_gpu
                * is_correct[valid].sum()
                / valid.sum()
            )

            acc_msk = (
                batch_size_this_gpu
                * is_correct[input_maskout & valid].sum()
                / (input_maskout & valid).sum()
            )

            acc_kpt = (
                batch_size_this_gpu
                * is_correct[~input_maskout & valid].sum()
                / (~input_maskout & valid).sum()
            )
            if config.distributed:
                # Fetch results from other GPUs
                dist.reduce(acc_all, 0, op=dist.ReduceOp.SUM)
                dist.reduce(acc_msk, 0, op=dist.ReduceOp.SUM)
                dist.reduce(acc_kpt, 0, op=dist.ReduceOp.SUM)
            acc_epoch += acc_msk
            acc_kpt_epoch += acc_kpt
            acc_all_epoch += acc_all

            # Total batch size
            if config.distributed:
                batch_size = torch.tensor(batch_size_this_gpu, device=device)
                dist.reduce(batch_size, 0, op=dist.ReduceOp.SUM)
                batch_size = batch_size.item()
            else:
                batch_size = batch_size_this_gpu
            n_samples += batch_size

            if batch_idx % (config.print_interval * 10) == 0:
                print(
                    "Eval",
                    " Step:{:6d}/{}".format(batch_idx + 1, len(dataloader)),
                    " Loss:{:8.5f}".format(loss_batch / batch_size),
                    " AccMask:{:6.2f}%".format(100.0 * acc_msk / batch_size),
                    " AccSeen:{:6.2f}%".format(100.0 * acc_kpt / batch_size),
                    flush=True,
                )

    results = {
        "loss": loss_epoch / n_samples,
        "accuracy": 100.0 * acc_epoch / n_samples,
        "accuracy_unmasked": 100.0 * acc_kpt_epoch / n_samples,
        "accuracy_overall": 100.0 * acc_all_epoch / n_samples,
        "n_samples": n_samples,
    }
    return results


def get_parser():
    r"""
    Build argument parser for the command line interface.

    Returns
    -------
    parser : argparse.ArgumentParser
        CLI argument parser.
    """
    import argparse
    import sys

    # Use the name of the file called to determine the name of the program
    prog = os.path.split(sys.argv[0])[1]
    if prog == "__main__.py" or prog == "__main__":
        # If the file is called __main__.py, go up a level to the module name
        prog = os.path.split(__file__)[1]
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Pretrain BarcodeBERT.",
        add_help=False,
    )
    # Help arg ----------------------------------------------------------------
    group = parser.add_argument_group("Help")
    group.add_argument(
        "--help",
        "-h",
        action="help",
        help="Show this help message and exit.",
    )
    # Dataset args ------------------------------------------------------------
    group = parser.add_argument_group("Dataset")
    group.add_argument(
        "--dataset",
        dest="dataset_name",
        type=str,
        default="BIOSCAN-5M",
        help="Name of the dataset to learn. Default: %(default)s",
    )
    group.add_argument(
        "--data_dir",
        "--data-dir",
        dest="data_dir",
        type=str,
        default=None,
        help="Directory within which the dataset can be found. Default is the directory <repo>/data.",
    )
    group.add_argument(
        "--tokenizer",
        type=str,
        default="kmer",
        help="Name of tokenizer to use for DNA sequences. Default: %(default)s",
    )
    group.add_argument(
        "--k-mer",
        "--k_mer",
        type=int,
        default=4,
        help="Size of k-mer to use for DNA tokenization. Default: %(default)s",
    )
    group.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Stride to use for DNA tokenization. Default: %(default)s",
    )
    group.add_argument(
        "--max-len",
        "--max_len",
        type=int,
        default=660,
        help="Maximum length of input sequences. Default: %(default)s",
    )
    group.add_argument(
        "--subsample",
        type=int,
        default=0,
        help=(
            "Pretrain on a fixed random subset of this many sequences from "
            "pre_training.csv (0 = use all of it). Intended for small-scale "
            "proxy runs that rank candidate configurations cheaply before one "
            "is promoted to a full-budget run. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--subsample-seed", "--subsample_seed", dest="subsample_seed", type=int, default=0,
        help=(
            "Seed for --subsample. Hold it fixed across the arms of a "
            "comparison so they see identical data. Default: %(default)s"
        ),
    )
    # Architecture args -------------------------------------------------------
    group = parser.add_argument_group("Architecture")
    group.add_argument(
        "--model",
        "--encoder",
        "--arch",
        "--architecture",
        dest="arch",
        type=str,
        default="transformer",
        choices=[
            "transformer",
            "convnova",
            "convnova_gem",
            "convnova_former",
            "convnova_perceiver",
            "convnova_pyramid",
        ],
        help=(
            "Model architecture. 'transformer' is BarcodeBERT and 'convnova' is the "
            "unchanged ConvNova baseline; the convnova_* hybrids add a learned "
            "readout and, for convnova_former, transformer blocks. "
            "Default: %(default)s"
        ),
    )

    # Pretraining objective ----------------------------------------------------
    group = parser.add_argument_group("Pretraining objective")
    group.add_argument(
        "--objective", type=str, default="mlm", choices=["mlm", "mae"],
        help=(
            "'mlm' is the original in-place masked-language model. 'mae' adds "
            "(a) an explicit 'this position is hidden' input channel, so the "
            "encoder is told where the holes are instead of spending capacity "
            "modelling a mask symbol it will never see at evaluation time, and "
            "(b) a small asymmetric decoder that reconstructs from context, so "
            "the encoder's output does not have to be reconstruction-ready. "
            "convnova_* architectures only. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--mask-mode", "--mask_mode", dest="mask_mode", type=str, default="iid",
        choices=list(MASK_MODES),
        help=(
            "'iid' hides nucleotides independently (the original behaviour). "
            "'span' hides contiguous runs, which removes the local-interpolation "
            "shortcut a dilated CNN otherwise has. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--mask-mean-span", "--mask_mean_span", dest="mask_mean_span", type=int, default=8,
        help="Run length for --mask-mode span. Default: %(default)s",
    )
    group.add_argument(
        "--decoder-layers", "--decoder_layers", dest="decoder_layers", type=int, default=2,
        help="Blocks in the MAE decoder (0 disables it). Default: %(default)s",
    )
    group.add_argument(
        "--decoder-kind", "--decoder_kind", dest="decoder_kind", type=str, default="conv",
        choices=["conv", "transformer"],
        help="MAE decoder block type. Default: %(default)s",
    )
    group.add_argument(
        "--decoder-heads", "--decoder_heads", dest="decoder_heads", type=int, default=4,
        help="Attention heads when --decoder-kind transformer. Default: %(default)s",
    )
    group.add_argument(
        "--decoder-kernel", "--decoder_kernel", dest="decoder_kernel", type=int, default=9,
        help="Conv kernel when --decoder-kind conv. Default: %(default)s",
    )

    # ConvNova / hybrid architecture args --------------------------------------
    group = parser.add_argument_group("ConvNova hybrids")
    group.add_argument(
        "--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=256,
        help="ConvNova channel width. Default: %(default)s",
    )
    group.add_argument(
        "--num-cnn-stacks", "--num_cnn_stacks", dest="num_cnn_stacks", type=int, default=2,
        help="ConvNova stacks (num_layers = 5 * this). Default: %(default)s",
    )
    group.add_argument(
        "--dropout", type=float, default=0.1,
        help="Dropout probability. Default: %(default)s",
    )
    group.add_argument(
        "--pool", type=str, default="auto",
        choices=["auto", "mean", "max", "meanmax", "gem", "gem_power", "attn", "perceiver", "pyramid"],
        help=(
            "Pooling head that produces the sequence embedding kNN/ZSC read. "
            "'auto' uses each architecture's own default. Override it to ablate "
            "the readout while holding the encoder fixed. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--global-context", "--global_context", dest="global_context", type=str, default="film",
        choices=["none", "add", "film"],
        help=(
            "Route the pooled vector back into the token stream before the MLM "
            "head, so MLM gradients reach the pooling head. Without this a "
            "learned pooling head never trains. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--former-layers", "--former_layers", dest="former_layers", type=int, default=2,
        help="Transformer blocks on top of ConvNova (convnova_former). Default: %(default)s",
    )
    group.add_argument(
        "--former-heads", "--former_heads", dest="former_heads", type=int, default=4,
        help="Attention heads in those blocks. Default: %(default)s",
    )
    group.add_argument(
        "--n-latents", "--n_latents", dest="n_latents", type=int, default=8,
        help="Latent queries for the perceiver pooling head. Default: %(default)s",
    )
    group.add_argument(
        "--pool-heads", "--pool_heads", dest="pool_heads", type=int, default=4,
        help="Attention heads inside the perceiver pooling head. Default: %(default)s",
    )
    group.add_argument(
        "--gem-init-p", "--gem_init_p", dest="gem_init_p", type=float, default=1.0,
        help="Initial GeM exponent (0 -> mean, large -> max). Default: %(default)s",
    )
    group.add_argument(
        "--pyramid-depths", "--pyramid_depths", dest="pyramid_depths", type=str, default="2,5,-1",
        help="Comma-separated encoder depths for the pyramid readout. Default: %(default)s",
    )

    # Sequence-level objective args --------------------------------------------
    group = parser.add_argument_group("Sequence-level self-supervision")
    group.add_argument(
        "--seq-loss", "--seq_loss", dest="seq_loss", type=str, default="none",
        choices=["none", "vicreg", "barlow"],
        help=(
            "Auxiliary objective on the pooled embedding, using two independently "
            "masked views per barcode. 'none' reproduces MLM-only training. "
            "Default: %(default)s"
        ),
    )
    group.add_argument(
        "--seq-loss-weight", "--seq_loss_weight", dest="seq_loss_weight", type=float, default=1.0,
        help="Weight of the sequence loss relative to MLM. Default: %(default)s",
    )
    group.add_argument(
        "--proj-hidden-dim", "--proj_hidden_dim", dest="proj_hidden_dim", type=int, default=2048,
        help="Expander hidden width. Default: %(default)s",
    )
    group.add_argument(
        "--proj-out-dim", "--proj_out_dim", dest="proj_out_dim", type=int, default=2048,
        help="Expander output width. Default: %(default)s",
    )
    group.add_argument(
        "--proj-layers", "--proj_layers", dest="proj_layers", type=int, default=3,
        help="Expander depth. Default: %(default)s",
    )
    group.add_argument("--vicreg-sim", dest="vicreg_sim", type=float, default=25.0,
                       help="VICReg invariance coefficient. Default: %(default)s")
    group.add_argument("--vicreg-std", dest="vicreg_std", type=float, default=25.0,
                       help="VICReg variance coefficient. Default: %(default)s")
    group.add_argument("--vicreg-cov", dest="vicreg_cov", type=float, default=1.0,
                       help="VICReg covariance coefficient. Default: %(default)s")
    group.add_argument("--barlow-lambda", dest="barlow_lambda", type=float, default=5e-3,
                       help="Barlow Twins off-diagonal coefficient. Default: %(default)s")

    group = parser.add_argument_group("Architecture (transformer)")
    group.add_argument(
        "--n-layers",
        "--n_layers",
        type=int,
        default=12,
        help="Number of layers in the transformer. Default: %(default)s",
    )
    group.add_argument(
        "--n-heads",
        "--n_heads",
        type=int,
        default=12,
        help="Number of attention heads in the transformer. Default: %(default)s",
    )
    # Optimization args -------------------------------------------------------
    group = parser.add_argument_group("Optimization routine")
    group.add_argument(
        "--epochs",
        type=int,
        default=35,
        help="Number of epochs to train for. Default: %(default)s",
    )
    group.add_argument(
        "--lr",
        dest="lr_relative",
        type=float,
        default=0.0001,
        help=(
            f"Maximum learning rate, set per {BASE_BATCH_SIZE} batch size."
            " The actual learning rate used will be scaled up by the total"
            " batch size (across all GPUs). Default: %(default)s"
        ),
    )
    group.add_argument(
        "--weight-decay",
        "--weight_decay",
        "--wd",
        dest="weight_decay",
        type=float,
        default=0.0,
        help="Weight decay. Default: %(default)s",
    )
    group.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        help="Name of optimizer (case-sensitive). Default: %(default)s",
    )
    group.add_argument(
        "--scheduler",
        type=str,
        default="OneCycle",
        help="Learning rate scheduler. Default: %(default)s",
    )

    group.add_argument(
        "--mask-ratio",
        "--mask_ratio",
        dest="mask_ratio",
        type=float,
        default=0.10,
        help="Fraction of valid tokens to mask during MLM. Default: %(default)s",
    )
    group.add_argument(
        "--amp",
        type=str,
        default="none",
        choices=["none", "fp16", "bf16", "auto"],
        help=(
            "Mixed precision. 'none' reproduces the original fp32 training; "
            "'bf16' is recommended on A100/L4; 'fp16' is the right choice on "
            "T4/P100/V100 (no native bf16). 'auto' picks bf16 on Ampere+ and "
            "fp16 otherwise. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--max-grad-norm",
        "--max_grad_norm",
        dest="max_grad_norm",
        type=float,
        default=0.0,
        help="Gradient-norm clipping threshold; 0 disables it. Default: %(default)s"
    )
    parser.add_argument(
        "--tokenize-n-nucleotide",
        "--tokenize_n_nucleotide",
        "--tokenize-n",
        "--tokenize_n",
        dest="tokenize_n_nucleotide",
        action="store_true",
        help="Include N as a valid character in tokenization. If false, all kmers including Ns will be mappend to [UNK]",
    )
    # Output checkpoint args --------------------------------------------------
    group = parser.add_argument_group("Output checkpoint")
    group.add_argument(
        "--models-dir",
        type=str,
        default="model_checkpoints",
        metavar="PATH",
        help="Output directory for all models. Ignored if --checkpoint is set. Default: %(default)s",
    )
    group.add_argument(
        "--checkpoint",
        dest="checkpoint_path",
        default="",
        type=str,
        metavar="PATH",
        help=(
            "Save and resume partially trained model and optimizer state from this checkpoint."
            " Overrides --models-dir."
        ),
    )
    group.add_argument(
        "--save-best-model",
        action="store_true",
        help="Save a copy of the model with best validation performance.",
    )
    # Reproducibility args ----------------------------------------------------
    group = parser.add_argument_group("Reproducibility")
    group.add_argument(
        "--seed",
        type=int,
        help="Random number generator (RNG) seed. Default: not controlled",
    )
    group.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable non-deterministic features of cuDNN.",
    )
    # Hardware configuration args ---------------------------------------------
    group = parser.add_argument_group("Hardware configuration")
    group.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size_per_gpu",
        type=int,
        default=16,
        help=(
            "Batch size per GPU. The total batch size will be this value times"
            " the total number of GPUs used. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--cpu-workers",
        "--cpu_workers",
        "--workers",
        dest="cpu_workers",
        type=int,
        help=(
            "DataLoader worker processes PER GPU PROCESS. Default: available CPUs "
            "divided by the number of GPU processes (e.g. 2 on a 4-vCPU, 2-GPU Kaggle box)."
        ),
    )
    group.add_argument(
        "--ddp-find-unused",
        "--ddp_find_unused",
        dest="ddp_find_unused",
        type=str,
        default="auto",
        choices=["auto", "on", "off"],
        help=(
            "DistributedDataParallel find_unused_parameters. 'auto' probes the "
            "model once and enables it only if some parameter gets no gradient "
            "(required, or DDP hangs); 'on'/'off' force it. Default: %(default)s"
        ),
    )
    group.add_argument(
        "--no-cuda",
        action="store_true",
        help="Use CPU only, no GPUs.",
    )
    group.add_argument(
        "--gpu",
        "--local-rank",
        dest="local_rank",
        default=None,
        type=int,
        help="Index of GPU to use when training a single process. (Ignored for distributed training.)",
    )
    # Logging args ------------------------------------------------------------
    group = parser.add_argument_group("Debugging and logging")
    group.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="Number of batches between each log to wandb (if enabled). Default: %(default)s",
    )
    group.add_argument(
        "--print-interval",
        type=int,
        default=None,
        help="Number of batches between each print to STDOUT. Default: same as LOG_INTERVAL.",
    )
    group.add_argument(
        "--log-wandb",
        action="store_true",
        help="Log results with Weights & Biases https://wandb.ai",
    )
    group.add_argument(
        "--disable-wandb",
        "--disable_wandb",
        "--no-wandb",
        dest="disable_wandb",
        action="store_true",
        help="Overrides --log-wandb and ensures wandb is always disabled.",
    )
    group.add_argument(
        "--wandb-entity",
        type=str,
        default="uoguelph_mlrg",
        help="The entity (organization) within which your wandb project is located. Default: %(default)s",
    )
    group.add_argument(
        "--wandb-project",
        type=str,
        default="BarcodeBERT",
        help="Name of project on wandb, where these runs will be saved. Default: %(default)s",
    )
    group.add_argument(
        "--run-name",
        type=str,
        help="Human-readable identifier for the model run or job. Used to name the run on wandb.",
    )
    group.add_argument(
        "--run-id",
        type=str,
        help="Unique identifier for the model run or job. Used as the run ID on wandb.",
    )

    return parser


def cli():
    r"""Command-line interface for model training."""
    parser = get_parser()
    config = parser.parse_args()
    # If stride value is ommited., then it is equal to k_mer
    if not config.stride:
        config.stride = config.k_mer
    # Handle disable_wandb overriding log_wandb and forcing it to be disabled.
    if config.disable_wandb:
        config.log_wandb = False
    del config.disable_wandb
    return run(config)


if __name__ == "__main__":
    cli()
