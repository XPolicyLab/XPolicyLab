# Copyright 2025 2toINF (https://github.com/2toINF)
# SPDX-License-Identifier: Apache-2.0
# Adapted from 2toinf/X-VLA; see licenses/X-VLA-Apache-2.0.txt.
# Modifications: input validation, FastWAM introspection, explicit batched matmul.

"""Per-domain action projections following X-VLA's DomainAwareLinear.

Reference: 2toinf/X-VLA, commit 6bc2513f5f1cbec715cc668b414392a6cae5c671,
models/transformer.py. Keep the upstream flattened Xavier initialization and
input-by-output weight orientation. FastWAM retains its own state/time paths.

Provenance:
    Internal source: archived NOE extraction (F043).
    Source SHA256: 7b20292fa375f39599641446e66024b253986dc47ffc22c0d2032a6e5181e267.
    Upstream: X-VLA: models/transformer.py::DomainAwareLinear @ 6bc2513f5f1cbec715cc668b414392a6cae5c671.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F043 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch
from torch import nn


class DomainAwareLinear(nn.Module):
    """Retain the source ``DomainAwareLinear`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::DomainAwareLinear; see module provenance (F043).
    """

    def __init__(self, input_size: int, output_size: int, num_domains: int):
        """Retain the source ``DomainAwareLinear.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::DomainAwareLinear.__init__; see module provenance
            (F043).
        """
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.fc = nn.Embedding(num_domains, input_size * output_size)
        self.bias = nn.Embedding(num_domains, output_size)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.bias.weight)

    @property
    def weight(self):
        """Device/dtype introspection used by ActionDiT's RoPE setup.

        Provenance:
            Extracted from archived NOE source::DomainAwareLinear.weight; see module provenance
            (F043).
        """
        return self.fc.weight

    def forward(self, x: torch.Tensor, domain_ids: torch.Tensor):
        """Retain the source ``DomainAwareLinear.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::DomainAwareLinear.forward; see module provenance
            (F043).
        """
        if x.ndim not in (2, 3) or x.shape[-1] != self.input_size:
            raise ValueError("Domain projection expects [B,I] or [B,T,I]")
        if domain_ids.dtype != torch.long or domain_ids.shape != (x.shape[0],):
            raise ValueError("domain_ids must be int64 [B]")
        weights = self.fc(domain_ids).view(-1, self.input_size, self.output_size)
        bias = self.bias(domain_ids).unsqueeze(1)
        y = torch.bmm(x.unsqueeze(1) if x.ndim == 2 else x, weights) + bias
        return y.squeeze(1) if x.ndim == 2 else y
