"""
ConvNova CNN backbone -- VENDORED, third-party source.

Origin
------
Copied from the official ConvNova implementation,
``convnova/src/models/ConvNova/convnova.py``:

    ConvNova: Revisiting Convolution Architecture in the Realm of DNA
    Foundation Models. ICLR 2025.
    https://github.com/aim-uofa/ConvNova  |  https://arxiv.org/abs/2502.18538

It is vendored here so that this repository is self-contained: the previous
wrapper did ``sys.path.append("/content/ConvNova-main/convnova")``, which tied
the code to one Colab path and required a second checkout. Nothing about the
model was changed except the two additions listed below; the architecture,
initialization and forward pass are byte-for-byte the upstream ones, so a
``--arch convnova`` run here is the same model as before.

Local modifications (both additive, both off by default)
--------------------------------------------------------
1. ``CNNModel.encode`` gained ``return_all_layers``. When True it also returns
   the per-block feature maps, which the ``convnova_pyramid`` hybrid reads to
   build a multi-scale readout. When False (default) behaviour is unchanged.
2. ``CNNModel.encode`` gained an ignored ``attention_mask`` parameter, so that
   it can be called with the same signature as the hybrids.
3. ``CNNModel.__init__`` gained ``extra_input_channels`` (default 0) and
   ``CNNModel.encode`` gained ``aux`` (default None). When non-zero, that many
   extra channels are concatenated to the one-hot nucleotide input before the
   first convolution. This is what the MAE objective uses to tell the encoder
   *which positions are hidden*, instead of making it infer that from a mask
   symbol. With the default of 0 the input tensor, the layer shapes and the
   forward pass are byte-for-byte the upstream ones.

Please consult the upstream repository for its licence terms before
redistributing.
"""

import copy
from collections import namedtuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[None, :, None] * x + self.bias[None, :, None]
            return x    

def get_dilation_schedule(dilation_base, dilation_max, num_layers, small=True):
    if small:
        return [
            1 if i < 2 else min(dilation_max, dilation_base ** (i - 2))
            for i in range(num_layers)
        ]
    else:
        return [
            min(dilation_max, dilation_base ** i)
            for i in range(num_layers)
        ]

def build_conv_layers(hidden_dim, kernel_size, num_layers, num_stacks, dilation_base, dilation_max):
    dilations = get_dilation_schedule(dilation_base, dilation_max, num_layers)
    conv_layers = []
    
    for d in dilations:
        padding = (kernel_size - 1) // 2 * d
        conv_layers.append(nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, dilation=d, padding=padding)) # this is one "GCB" in the paper
    
    conv_layers = nn.ModuleList([copy.deepcopy(layer) for layer in conv_layers for _ in range(num_stacks)])
    return conv_layers

class CNNModel(nn.Module):
    def __init__(self, args, alphabet_size, for_representation=False, pretrain=False, dilation=2, kernel_size=9, num_conv1d=5, d_inner=2, final_conv=False, ffn=True, extra_input_channels=0, **kwargs):
        super().__init__()
        self.alphabet_size = alphabet_size
        self.extra_input_channels = int(extra_input_channels)
        self.args = args
        self.for_representation = for_representation
        self.d_model = args.hidden_dim
        self.pretrain = pretrain
        self.num_conv1d = num_conv1d
        self.d_inner = d_inner
        self.use_final_conv = final_conv
        self.num_layers = self.num_conv1d * args.num_cnn_stacks
        self.num_cnn_stacks = args.num_cnn_stacks
        self.hidden_dim = int(1.42*args.hidden_dim)
        self.ffn = ffn

        inp_size = self.alphabet_size + self.extra_input_channels

        self.linear = nn.Conv1d(inp_size, args.hidden_dim, kernel_size=9, padding=4)
        
        self.rc_linear = nn.Conv1d(inp_size, args.hidden_dim, kernel_size=9, padding=4)
        self.convs = build_conv_layers(args.hidden_dim, kernel_size, self.num_conv1d, args.num_cnn_stacks, dilation_base=dilation, dilation_max=1024)
        self.gates = build_conv_layers(args.hidden_dim, kernel_size, self.num_conv1d, args.num_cnn_stacks, dilation_base=dilation, dilation_max=1024)

        if ffn:
            self.mlpgroup2 = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(args.hidden_dim, int(args.hidden_dim)),
                    nn.GELU(),
                    nn.LayerNorm(args.hidden_dim),
                )
                for _ in range(self.num_layers)
            ])

        self.milinear = nn.Sequential(nn.Linear(args.hidden_dim, args.hidden_dim*self.d_inner),
                                        nn.GELU(),
                                        nn.Linear(args.hidden_dim*self.d_inner, args.hidden_dim*self.d_inner),
                                        nn.LayerNorm(args.hidden_dim*self.d_inner),
                                        nn.Linear(args.hidden_dim*self.d_inner, args.hidden_dim*self.d_inner),
                                        nn.GELU(),
                                        nn.Linear(args.hidden_dim*self.d_inner, args.hidden_dim),
                                        nn.LayerNorm(args.hidden_dim))
        self.norms = nn.ModuleList([nn.LayerNorm(args.hidden_dim) for _ in range(self.num_layers)])
        self.rc_norms = nn.ModuleList([nn.LayerNorm(args.hidden_dim) for _ in range(self.num_layers)])
        if self.use_final_conv:
            self.final_conv = nn.Sequential(nn.Conv1d(args.hidden_dim, args.hidden_dim, kernel_size=1),
                                    nn.GELU(),
                                    nn.Conv1d(args.hidden_dim, args.hidden_dim, kernel_size=1))
        if pretrain:
            self.out_linear = nn.Linear(args.hidden_dim, self.alphabet_size)
        self.dropout = nn.Dropout(args.dropout)


    def encode(self, seq, attention_mask=None, return_all_layers=False, aux=None):
        """
        Return sequence embeddings before the MLM head.

        Parameters
        ----------
        seq : torch.Tensor
            Nucleotide ids, shape ``(batch, length)``. A ``(seq, mask)`` tuple
            is also accepted, for compatibility with the upstream call style.
        attention_mask : torch.Tensor, optional
            Accepted and ignored. Convolutions are local and the padding symbol
            is a real vocabulary entry (N = 4), so the mask is not needed here;
            the parameter exists so that this method has the same signature as
            the hybrid encoders.
        return_all_layers : bool, default=False
            If True, also return the list of per-block feature maps, each of
            shape ``(batch, length, hidden_dim)``. Used by the multi-scale
            ``convnova_pyramid`` readout.

        Returns
        -------
        feat : torch.Tensor
            Shape ``(batch, sequence_length, hidden_dim)``.
        all_layers : list of torch.Tensor
            Only when ``return_all_layers`` is True.
        """

        if isinstance(seq, tuple):
            seq = seq[0]

        layer_outputs = [] if return_all_layers else None

        # ---------- original encoder ----------

        N = seq == 4

        rc_seq = 3 - seq
        rc_seq[N] = 4

        rc_seq = torch.nn.functional.one_hot(
            rc_seq,
            num_classes=self.alphabet_size,
        ).float()

        seq = torch.nn.functional.one_hot(
            seq,
            num_classes=self.alphabet_size,
        ).float()

        if self.extra_input_channels:
            # (B, L, extra). Zeros when the caller supplies nothing, which is
            # the eval-time / no-masking case.
            if aux is None:
                aux = seq.new_zeros(seq.shape[0], seq.shape[1], self.extra_input_channels)
            else:
                aux = aux.to(seq.dtype)
                if aux.dim() == 2:
                    aux = aux.unsqueeze(-1)
                if aux.shape[-1] != self.extra_input_channels:
                    raise ValueError(
                        f"aux has {aux.shape[-1]} channels, expected "
                        f"{self.extra_input_channels}."
                    )
            seq = torch.cat([seq, aux], dim=-1)
            # The reverse-complement branch sees the same side information: a
            # position that is hidden is hidden on both strands.
            rc_seq = torch.cat([rc_seq, aux], dim=-1)

        feat = seq.permute(0, 2, 1)
        feat = F.gelu(self.linear(feat))

        rc_feat = rc_seq.permute(0, 2, 1)
        rc_feat = F.gelu(self.rc_linear(rc_feat))

        for i in range(self.num_layers):

            h = self.dropout(feat.clone())
            rc_h = self.dropout(rc_feat.clone())

            h = self.norms[i](h.permute(0, 2, 1))
            rc_h = self.rc_norms[i](rc_h.permute(0, 2, 1))

            g = torch.sigmoid(
                self.gates[i](rc_h.permute(0, 2, 1))
            )

            h = F.gelu(
                self.convs[i](h.permute(0, 2, 1))
            )

            feat = h * g + feat
            rc_feat = g + rc_feat

            if self.ffn:
                feat = (
                    self.mlpgroup2[i](feat.permute(0,2,1))
                    .permute(0,2,1)
                    + feat
                )

            if return_all_layers:
                # (batch, hidden, length) -> (batch, length, hidden)
                layer_outputs.append(feat.permute(0, 2, 1))

        feat = (
            self.milinear(
                feat.permute(0,2,1)
            ).permute(0,2,1)
            + feat
        )

        if self.use_final_conv:
            feat = self.final_conv(feat)

        feat = feat.permute(0,2,1)

        if return_all_layers:
            layer_outputs.append(feat)
            return feat, layer_outputs

        return feat


    def forward(self, seq, t=None, cls = None, return_embedding=False, state=None):
        if self.pretrain:
            mask = seq[1]
            seq = seq[0]
        
        # ACGTN - 01234
        N = seq==4
        rc_seq = 3-seq
        rc_seq[N] = 4

        rc_seq = torch.nn.functional.one_hot(rc_seq, num_classes=self.alphabet_size).type(torch.float32)
        seq = torch.nn.functional.one_hot(seq, num_classes=self.alphabet_size).type(torch.float32)

        feat = seq.permute(0, 2, 1)
        feat = F.gelu(self.linear(feat))
        rc_feat = rc_seq.permute(0,2,1)
        rc_feat = F.gelu(self.rc_linear(rc_feat))

        for i in range(self.num_layers):
            h = self.dropout(feat.clone())
            rc_h = self.dropout(rc_feat.clone())
            h = self.norms[i]((h).permute(0, 2, 1))
            rc_h = self.rc_norms[i]((rc_h).permute(0,2,1))
            g = F.sigmoid(self.gates[i](rc_h.permute(0, 2, 1)))
            h = F.gelu(self.convs[i](h.permute(0, 2, 1)))
            feat = h*g + feat
            rc_feat = g + rc_feat
            if self.ffn:
                feat = self.mlpgroup2[i](feat.permute(0,2,1)).permute(0,2,1) + feat
        
        feat = self.milinear(feat.permute(0,2,1)).permute(0,2,1)+feat
        if self.use_final_conv:
            feat = self.final_conv(feat)
        feat = feat.permute(0, 2, 1)

        if not self.pretrain:
            if self.for_representation:
                return feat, None
            else:
                feat = self.out_linear(feat)
            return feat
        else:
            lm_logits = self.out_linear(feat)

            CausalLMOutput = namedtuple("CausalLMOutput", ["logits"])
            return CausalLMOutput(logits=(lm_logits, mask)), None

    @property
    def d_output(self):
        """Model /embedding dimension, used for decoder mapping."""
        if getattr(self, "d_model", None) is None:
            raise NotImplementedError("SequenceModule instantiation must set d_output")
        return self.d_model
