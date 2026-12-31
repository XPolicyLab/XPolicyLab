"""Encode text conditions with the adapted Wan T5 encoder.

Provenance:
    Internal source: archived NOE extraction (F051).
    Source SHA256: 904f4a5bb416945f6b9cb8a2d9abd37e396ca628a0a80da73fcfb883144bc712.
    Upstream: FastWAM: src/fastwam/models/wan22/wan_video_text_encoder.py
    Local changes: The internal integration adaptation adds exact-fusion execution and local text loading behavior; retain the existing tokenizer contract.
    Audit record: F051 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
    Public comparison revision: FastWAM 7faa71108368fbb3b6885649f112af607427a2d4.
"""

import html
import math
import string

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

try:
    import ftfy
except ModuleNotFoundError:

    class _FTFY:
        """Retain the source ``_FTFY`` class with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_FTFY; see module provenance (F051). FastWAM
            lineage via internal integration; see the pinned comparison in the module record.
        """

        @staticmethod
        def fix_text(text):
            """Retain the source ``_FTFY.fix_text`` implementation with documented adaptations.

            Provenance:
                Extracted from archived NOE source::_FTFY.fix_text; see module provenance (F051).
                FastWAM lineage via internal integration; see the pinned comparison in the module record.
            """
            return text

    ftfy = _FTFY()
try:
    import regex as re
except ModuleNotFoundError:
    import re


def fp16_clamp(x):
    """Retain the source ``fp16_clamp`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::fp16_clamp; see module provenance (F051). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """
    if x.dtype == torch.float16 and torch.isinf(x).any():
        clamp = torch.finfo(x.dtype).max - 1000
        x = torch.clamp(x, min=-clamp, max=clamp)
    return x


class GELU(nn.Module):
    """Retain the source ``GELU`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::GELU; see module provenance (F051). FastWAM lineage
        via internal integration; see the pinned comparison in the module record.
    """

    def forward(self, x):
        """Retain the source ``GELU.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::GELU.forward; see module provenance (F051). FastWAM
            lineage via internal integration; see the pinned comparison in the module record.
        """
        return (
            0.5
            * x
            * (
                1.0
                + torch.tanh(
                    math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))
                )
            )
        )


class T5LayerNorm(nn.Module):
    """Retain the source ``T5LayerNorm`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::T5LayerNorm; see module provenance (F051). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(self, dim, eps=1e-6):
        """Retain the source ``T5LayerNorm.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5LayerNorm.__init__; see module provenance (F051).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super(T5LayerNorm, self).__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """Retain the source ``T5LayerNorm.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5LayerNorm.forward; see module provenance (F051).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        x = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            x = x.type_as(self.weight)
        return self.weight * x


class T5Attention(nn.Module):
    """Retain the source ``T5Attention`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::T5Attention; see module provenance (F051). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(self, dim, dim_attn, num_heads, dropout=0.1):
        """Retain the source ``T5Attention.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5Attention.__init__; see module provenance (F051).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        assert dim_attn % num_heads == 0
        super(T5Attention, self).__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads

        # layers
        self.q = nn.Linear(dim, dim_attn, bias=False)
        self.k = nn.Linear(dim, dim_attn, bias=False)
        self.v = nn.Linear(dim, dim_attn, bias=False)
        self.o = nn.Linear(dim_attn, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        # When True, build the bias in one pass and run the softmax on the bf16
        # logits with float32 compute. Same values, fewer memory passes.
        self.exact_fusions = False

    def forward(self, x, context=None, mask=None, pos_bias=None):
        """x:          [B, L1, C].
        context:    [B, L2, C] or None.
        mask:       [B, L2] or [B, L1, L2] or None.

        Provenance:
            Extracted from archived NOE source::T5Attention.forward; see module provenance (F051).
            FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        # check inputs
        context = x if context is None else context
        b, n, c = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.q(x).view(b, -1, n, c)
        k = self.k(context).view(b, -1, n, c)
        v = self.v(context).view(b, -1, n, c)

        if self.exact_fusions:
            attn_bias = x.new_zeros(()) if pos_bias is None else pos_bias.to(x.dtype)
            if mask is not None:
                assert mask.ndim in [2, 3]
                mask = mask.view(b, 1, 1, -1) if mask.ndim == 2 else mask.unsqueeze(1)
                attn_bias = torch.where(
                    mask == 0,
                    torch.tensor(
                        torch.finfo(x.dtype).min, dtype=x.dtype, device=x.device
                    ),
                    attn_bias,
                )
            attn = torch.einsum("binc,bjnc->bnij", q, k) + attn_bias
            attn = F.softmax(attn, dim=-1, dtype=torch.float32).type_as(attn)
            x = torch.einsum("bnij,bjnc->binc", attn, v)
            x = x.reshape(b, -1, n * c)
            x = self.o(x)
            x = self.dropout(x)
            return x

        # attention bias
        attn_bias = x.new_zeros(b, n, q.size(1), k.size(1))
        if pos_bias is not None:
            attn_bias += pos_bias
        if mask is not None:
            assert mask.ndim in [2, 3]
            mask = mask.view(b, 1, 1, -1) if mask.ndim == 2 else mask.unsqueeze(1)
            attn_bias.masked_fill_(mask == 0, torch.finfo(x.dtype).min)

        # compute attention (T5 does not use scaling)
        attn = torch.einsum("binc,bjnc->bnij", q, k) + attn_bias
        attn = F.softmax(attn.float(), dim=-1).type_as(attn)
        x = torch.einsum("bnij,bjnc->binc", attn, v)

        # output
        x = x.reshape(b, -1, n * c)
        x = self.o(x)
        x = self.dropout(x)
        return x


class T5FeedForward(nn.Module):
    """Retain the source ``T5FeedForward`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::T5FeedForward; see module provenance (F051).
        FastWAM lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(self, dim, dim_ffn, dropout=0.1):
        """Retain the source ``T5FeedForward.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5FeedForward.__init__; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super(T5FeedForward, self).__init__()
        self.dim = dim
        self.dim_ffn = dim_ffn

        # layers
        self.gate = nn.Sequential(nn.Linear(dim, dim_ffn, bias=False), GELU())
        self.fc1 = nn.Linear(dim, dim_ffn, bias=False)
        self.fc2 = nn.Linear(dim_ffn, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """Retain the source ``T5FeedForward.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5FeedForward.forward; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        x = self.fc1(x) * self.gate(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class T5SelfAttention(nn.Module):
    """Retain the source ``T5SelfAttention`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::T5SelfAttention; see module provenance (F051).
        FastWAM lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(
        self,
        dim,
        dim_attn,
        dim_ffn,
        num_heads,
        num_buckets,
        shared_pos=True,
        dropout=0.1,
    ):
        """Retain the source ``T5SelfAttention.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5SelfAttention.__init__; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super(T5SelfAttention, self).__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.shared_pos = shared_pos

        # layers
        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, dim_attn, num_heads, dropout)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, dim_ffn, dropout)
        self.pos_embedding = (
            None
            if shared_pos
            else T5RelativeEmbedding(num_buckets, num_heads, bidirectional=True)
        )

    def forward(self, x, mask=None, pos_bias=None):
        """Retain the source ``T5SelfAttention.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5SelfAttention.forward; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        e = pos_bias if self.shared_pos else self.pos_embedding(x.size(1), x.size(1))
        x = fp16_clamp(x + self.attn(self.norm1(x), mask=mask, pos_bias=e))
        x = fp16_clamp(x + self.ffn(self.norm2(x)))
        return x


class T5RelativeEmbedding(nn.Module):
    """Retain the source ``T5RelativeEmbedding`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::T5RelativeEmbedding; see module provenance (F051).
        FastWAM lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(self, num_buckets, num_heads, bidirectional, max_dist=128):
        """Retain the source ``T5RelativeEmbedding.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5RelativeEmbedding.__init__; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super(T5RelativeEmbedding, self).__init__()
        self.num_buckets = num_buckets
        self.num_heads = num_heads
        self.bidirectional = bidirectional
        self.max_dist = max_dist

        # layers
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def forward(self, lq, lk):
        """Retain the source ``T5RelativeEmbedding.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5RelativeEmbedding.forward; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        device = self.embedding.weight.device
        # rel_pos = torch.arange(lk).unsqueeze(0).to(device) - \
        #     torch.arange(lq).unsqueeze(1).to(device)
        rel_pos = torch.arange(lk, device=device).unsqueeze(0) - torch.arange(
            lq, device=device
        ).unsqueeze(1)
        rel_pos = self._relative_position_bucket(rel_pos)
        rel_pos_embeds = self.embedding(rel_pos)
        rel_pos_embeds = rel_pos_embeds.permute(2, 0, 1).unsqueeze(0)  # [1, N, Lq, Lk]
        return rel_pos_embeds.contiguous()

    def _relative_position_bucket(self, rel_pos):
        # preprocess
        """Retain the source ``T5RelativeEmbedding._relative_position_bucket`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::T5RelativeEmbedding._relative_position_bucket; see
            module provenance (F051). FastWAM lineage via internal integration; see the pinned comparison in
            the module record.
        """
        if self.bidirectional:
            num_buckets = self.num_buckets // 2
            rel_buckets = (rel_pos > 0).long() * num_buckets
            rel_pos = torch.abs(rel_pos)
        else:
            num_buckets = self.num_buckets
            rel_buckets = 0
            rel_pos = -torch.min(rel_pos, torch.zeros_like(rel_pos))

        # embeddings for small and large positions
        max_exact = num_buckets // 2
        rel_pos_large = (
            max_exact
            + (
                torch.log(rel_pos.float() / max_exact)
                / math.log(self.max_dist / max_exact)
                * (num_buckets - max_exact)
            ).long()
        )
        rel_pos_large = torch.min(
            rel_pos_large, torch.full_like(rel_pos_large, num_buckets - 1)
        )
        rel_buckets += torch.where(rel_pos < max_exact, rel_pos, rel_pos_large)
        return rel_buckets


def init_weights(m):
    """Retain the source ``init_weights`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::init_weights; see module provenance (F051). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """
    if isinstance(m, T5LayerNorm):
        nn.init.ones_(m.weight)
    elif isinstance(m, T5FeedForward):
        nn.init.normal_(m.gate[0].weight, std=m.dim**-0.5)
        nn.init.normal_(m.fc1.weight, std=m.dim**-0.5)
        nn.init.normal_(m.fc2.weight, std=m.dim_ffn**-0.5)
    elif isinstance(m, T5Attention):
        nn.init.normal_(m.q.weight, std=(m.dim * m.dim_attn) ** -0.5)
        nn.init.normal_(m.k.weight, std=m.dim**-0.5)
        nn.init.normal_(m.v.weight, std=m.dim**-0.5)
        nn.init.normal_(m.o.weight, std=(m.num_heads * m.dim_attn) ** -0.5)
    elif isinstance(m, T5RelativeEmbedding):
        nn.init.normal_(
            m.embedding.weight, std=(2 * m.num_buckets * m.num_heads) ** -0.5
        )


class WanTextEncoder(torch.nn.Module):
    """Retain the source ``WanTextEncoder`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::WanTextEncoder; see module provenance (F051).
        FastWAM lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(
        self,
        vocab=256384,
        dim=4096,
        dim_attn=4096,
        dim_ffn=10240,
        num_heads=64,
        num_layers=24,
        num_buckets=32,
        shared_pos=False,
        dropout=0.1,
    ):
        """Retain the source ``WanTextEncoder.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanTextEncoder.__init__; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        super(WanTextEncoder, self).__init__()
        self.dim = dim
        self.dim_attn = dim_attn
        self.dim_ffn = dim_ffn
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_buckets = num_buckets
        self.shared_pos = shared_pos

        # layers
        self.token_embedding = (
            vocab if isinstance(vocab, nn.Embedding) else nn.Embedding(vocab, dim)
        )
        self.pos_embedding = (
            T5RelativeEmbedding(num_buckets, num_heads, bidirectional=True)
            if shared_pos
            else None
        )
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                T5SelfAttention(
                    dim, dim_attn, dim_ffn, num_heads, num_buckets, shared_pos, dropout
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = T5LayerNorm(dim)

        # Skip costly random init when loading pretrained checkpoints.
        # Verified: checkpoint fully covers this module (missing/unexpected keys are both 0).
        # self.apply(init_weights)

    def forward(self, ids, mask=None):
        """Retain the source ``WanTextEncoder.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WanTextEncoder.forward; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        x = self.token_embedding(ids)
        x = self.dropout(x)
        e = self.pos_embedding(x.size(1), x.size(1)) if self.shared_pos else None
        for block in self.blocks:
            x = block(x, mask, pos_bias=e)
        x = self.norm(x)
        x = self.dropout(x)
        return x


def basic_clean(text):
    """Retain the source ``basic_clean`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::basic_clean; see module provenance (F051). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    """Retain the source ``whitespace_clean`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::whitespace_clean; see module provenance (F051).
        FastWAM lineage via internal integration; see the pinned comparison in the module record.
    """
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def canonicalize(text, keep_punctuation_exact_string=None):
    """Retain the source ``canonicalize`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::canonicalize; see module provenance (F051). FastWAM
        lineage via internal integration; see the pinned comparison in the module record.
    """
    text = text.replace("_", " ")
    if keep_punctuation_exact_string:
        text = keep_punctuation_exact_string.join(
            part.translate(str.maketrans("", "", string.punctuation))
            for part in text.split(keep_punctuation_exact_string)
        )
    else:
        text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class HuggingfaceTokenizer:
    """Retain the source ``HuggingfaceTokenizer`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::HuggingfaceTokenizer; see module provenance (F051).
        FastWAM lineage via internal integration; see the pinned comparison in the module record.
    """

    def __init__(self, name, seq_len=None, clean=None, **kwargs):
        """Retain the source ``HuggingfaceTokenizer.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::HuggingfaceTokenizer.__init__; see module
            provenance (F051). FastWAM lineage via internal integration; see the pinned comparison in the
            module record.
        """
        assert clean in (None, "whitespace", "lower", "canonicalize")
        self.name = name
        self.seq_len = seq_len
        self.clean = clean

        # init tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, sequence, **kwargs):
        """Retain the source ``HuggingfaceTokenizer.__call__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::HuggingfaceTokenizer.__call__; see module
            provenance (F051). FastWAM lineage via internal integration; see the pinned comparison in the
            module record.
        """
        return_mask = kwargs.pop("return_mask", False)

        # arguments
        _kwargs = {"return_tensors": "pt"}
        if self.seq_len is not None:
            _kwargs.update(
                {
                    "padding": "max_length",
                    "truncation": True,
                    "max_length": self.seq_len,
                }
            )
        _kwargs.update(**kwargs)

        # tokenization
        if isinstance(sequence, str):
            sequence = [sequence]
        if self.clean:
            sequence = [self._clean(u) for u in sequence]
        ids = self.tokenizer(sequence, **_kwargs)

        # output
        if return_mask:
            return ids.input_ids, ids.attention_mask
        else:
            return ids.input_ids

    def _clean(self, text):
        """Retain the source ``HuggingfaceTokenizer._clean`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::HuggingfaceTokenizer._clean; see module provenance
            (F051). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        """
        if self.clean == "whitespace":
            text = whitespace_clean(basic_clean(text))
        elif self.clean == "lower":
            text = whitespace_clean(basic_clean(text)).lower()
        elif self.clean == "canonicalize":
            text = canonicalize(basic_clean(text))
        return text
