# Copyright    2021  Xiaomi Corp.        (authors: Fangjun Kuang)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn as nn
from zapformer_modules import ScaledLinear


class Joiner(nn.Module):
    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        joiner_dim: int,
        vocab_size: int,
        lang_dim: int = 0,
        lang_cond_joiner: bool = False,
    ):
        super().__init__()

        self.encoder_proj = ScaledLinear(encoder_dim, joiner_dim, initial_scale=0.25)
        self.decoder_proj = ScaledLinear(decoder_dim, joiner_dim, initial_scale=0.25)
        self.output_linear = nn.Linear(joiner_dim, vocab_size)

        self.lang_cond_joiner = lang_cond_joiner
        if lang_cond_joiner:
            assert lang_dim > 0
            self.lang_proj = ScaledLinear(lang_dim, joiner_dim, initial_scale=0.25)

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_out: torch.Tensor,
        project_input: bool = True,
        lang_emb: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
          encoder_out:
            Output from the encoder. Its shape is (N, T, s_range, C).
          decoder_out:
            Output from the decoder. Its shape is (N, T, s_range, C).
          project_input:
            If true, apply input projections encoder_proj and decoder_proj.
            If this is false, it is the user's responsibility to do this
            manually.
          lang_emb:
            Language embedding of shape (N, lang_dim). Used when lang_cond_joiner=True.
        Returns:
          Return a tensor of shape (N, T, s_range, C).
        """
        assert encoder_out.ndim == decoder_out.ndim, (
            encoder_out.shape,
            decoder_out.shape,
        )

        if project_input:
            logit = self.encoder_proj(encoder_out) + self.decoder_proj(decoder_out)
        else:
            logit = encoder_out + decoder_out

        if self.lang_cond_joiner and lang_emb is not None:
            # lang_emb: (N, lang_dim) -> (N, joiner_dim) -> broadcast to (N, T, s_range, joiner_dim)
            lang_bias = self.lang_proj(lang_emb)
            if logit.ndim == 4:
                lang_bias = lang_bias[:, None, None, :]
            elif logit.ndim == 3:
                lang_bias = lang_bias[:, None, :]
            logit = logit + lang_bias

        # the scale of 2.0 is arbitrary, it is intended to modulate the speed at which joiner.output_linear trains,
        # make it train faster by reducing its scale.
        logit = 2.0 * self.output_linear(torch.tanh(logit))

        return logit
