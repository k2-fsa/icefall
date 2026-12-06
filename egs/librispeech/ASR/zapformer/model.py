# Copyright    2021-2023  Xiaomi Corp.        (authors: Fangjun Kuang,
#                                                       Wei Kang,
#                                                       Zengwei Yao)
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

from typing import List, Optional, Tuple

import k2
import torch
import torch.nn as nn
from torch import Tensor
from encoder_interface import EncoderInterface

from zapformer_modules import ScaledLinear
from icefall.utils import add_sos, make_pad_mask


class AsrModel(nn.Module):
    def __init__(
        self,
        encoder_embed: nn.Module,
        encoder: EncoderInterface,
        decoder: Optional[nn.Module] = None,
        joiner: Optional[nn.Module] = None,
        attention_decoder: Optional[nn.Module] = None,
        encoder_dim: int = 384,
        decoder_dim: int = 512,
        vocab_size: int = 500,
        use_transducer: bool = True,
        use_ctc: bool = False,
        use_attention_decoder: bool = False,
        use_lid: bool = False,
        num_inject_langs: int = 0,
        num_langs: int = 0,
        lang_dim: int = 64,
        use_lid_head: bool = False,
        lid_loss_scale: float = 0.1,
    ):
        """A joint CTC & Transducer ASR model with optional language identification.

        - Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks (http://imagine.enpc.fr/~obozinsg/teaching/mva_gm/papers/ctc.pdf)
        - Sequence Transduction with Recurrent Neural Networks (https://arxiv.org/pdf/1211.3711.pdf)
        - Pruned RNN-T for fast, memory-efficient ASR training (https://arxiv.org/pdf/2206.13236.pdf)

        Args:
          encoder_embed:
            It is a Convolutional 2D subsampling module. It converts
            an input of shape (N, T, idim) to an output of of shape
            (N, T', odim), where T' = (T-3)//2-2 = (T-7)//2.
          encoder:
            It is the transcription network in the paper. Its accepts
            two inputs: `x` of (N, T, encoder_dim) and `x_lens` of shape (N,).
            It returns two tensors: `logits` of shape (N, T, encoder_dim) and
            `logit_lens` of shape (N,).
          decoder:
            It is the prediction network in the paper. Its input shape
            is (N, U) and its output shape is (N, U, decoder_dim).
            It should contain one attribute: `blank_id`.
            It is used when use_transducer is True.
          joiner:
            It has two inputs with shapes: (N, T, encoder_dim) and (N, U, decoder_dim).
            Its output shape is (N, T, U, vocab_size). Note that its output contains
            unnormalized probs, i.e., not processed by log-softmax.
            It is used when use_transducer is True.
          use_transducer:
            Whether use transducer head. Default: True.
          use_ctc:
            Whether use CTC head. Default: False.
          use_attention_decoder:
            Whether use attention-decoder head. Default: False.
          use_lid:
            Whether to enable language identification features (lang embedding
            injection, lang token in sequence). Default: False.
          num_inject_langs:
            Number of language injection IDs (N head + other + auto). Used to
            build the shared ``lang_embedding``. Only used when use_lid is True.
          lang_dim:
            Dimension of the shared language embedding. Default: 64.
          use_lid_head:
            Whether to add an independent LID classification head (P0-alt).
            Default: False.
          lid_loss_scale:
            Weight for the LID head CE loss. Default: 0.1.
        """
        super().__init__()

        assert (
            use_transducer or use_ctc
        ), f"At least one of them should be True, but got use_transducer={use_transducer}, use_ctc={use_ctc}"

        assert isinstance(encoder, EncoderInterface), type(encoder)

        self.encoder_embed = encoder_embed
        self.encoder = encoder

        self.use_transducer = use_transducer
        if use_transducer:
            # Modules for Transducer head
            assert decoder is not None
            assert hasattr(decoder, "blank_id")
            assert joiner is not None

            self.decoder = decoder
            self.joiner = joiner

            self.simple_am_proj = ScaledLinear(
                encoder_dim, vocab_size, initial_scale=0.1,
            )
            self.simple_lm_proj = ScaledLinear(
                decoder_dim, vocab_size, initial_scale=0.1,
            )

        else:
            assert decoder is None
            assert joiner is None

        self.use_ctc = use_ctc
        if use_ctc:
            # Modules for CTC head
            self.ctc_output = nn.Sequential(
                ScaledLinear(encoder_dim, vocab_size, initial_scale=0.1),
                nn.LogSoftmax(dim=-1),
            )

        self.use_attention_decoder = use_attention_decoder
        if use_attention_decoder:
            self.attention_decoder = attention_decoder
        else:
            assert attention_decoder is None

        self.use_lid = use_lid
        self.lang_dim = lang_dim
        if use_lid:
            assert num_inject_langs > 0
            self.lang_embedding = nn.Embedding(num_inject_langs, lang_dim)
        else:
            assert num_inject_langs == 0

        self.use_lid_head = use_lid_head
        self.lid_loss_scale = lid_loss_scale
        if use_lid_head:
            assert use_lid
            assert num_langs > 0
            self.num_langs = num_langs
            # LID head predicts over the N output langs + <lang_other>, i.e. the
            # sequence lang tokens (excludes <lang_auto>).
            self.lid_head = ScaledLinear(encoder_dim, num_langs + 1, initial_scale=0.1)


    def forward_encoder(
            self, x: torch.Tensor, x_lens: torch.Tensor, aux_loss_scale: float = 0.0,
            lang_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute encoder outputs.
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.
          aux_loss_scale:
             auxiliary-loss scale, for scaling cosine losses in the encoders.
          sc_prob:
             stochastic-depth probability: not a layer skipping probabilty but the probabibilty
             of taking the output of a randomly chosen layer,  instead of the last layer.


        Returns:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
        """
        x, x_lens = self.encoder_embed(x, x_lens, aux_loss_scale=aux_loss_scale)
        # logging.info(f"Memory allocated after encoder_embed: {torch.cuda.memory_allocated() // 1000000}M")

        src_key_padding_mask = make_pad_mask(x_lens)   # (N, T)

        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)

        lang_emb = None
        if self.use_lid and lang_ids is not None:
            lang_emb = self.lang_embedding(lang_ids)  # (N, lang_dim)

        encoder_out, encoder_out_lens = self.encoder(x, x_lens, src_key_padding_mask,
                                                     aux_loss_scale=aux_loss_scale,
                                                     lang_emb=lang_emb)

        encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
        assert torch.all(encoder_out_lens > 0), (x_lens, encoder_out_lens)


        return encoder_out, encoder_out_lens


    def forward_ctc(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          targets:
            Target Tensor of shape (sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
        """
        # Compute CTC log-prob
        ctc_output = self.ctc_output(encoder_out)  # (N, T, C)


        # the calls to .long() were added as a workaround for a problem with
        # torch.nn.functional.ctc_loss() on newer torch versions.  Previously
        # instead of .long() we had .cpu().  This activates the use of CUDNN
        # because it only uses CUDNN if integer inputs are in int32 and on CPU.
        # (https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/LossCTC.cpp#L501)
        # But on more recent torch/cuda versions we were getting "RuntimeError: cuDNN error:
        # CUDNN_STATUS_EXECUTION_FAILED" if we use the CUDNN implementation.
        # We can't use (int32, CUDA) for the integer inputs because the torch implementation of ctc_loss
        # seems to have a bug with "int32" integer arguments (it returns infinity), so we call
        # .long() to use the torch implementation and avoid that bug.
        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs=ctc_output.permute(1, 0, 2),  # (T, N, C)
            targets=targets.long(),
            input_lengths=encoder_out_lens.long(),
            target_lengths=target_lengths.long(),
            reduction="sum",
        )
        return ctc_loss


    def forward_transducer(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        y: k2.RaggedTensor,
        y_lens: torch.Tensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        lang_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Transducer loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
        """
        # Now for the decoder, i.e., the prediction network
        blank_id = self.decoder.blank_id
        sos_y = add_sos(y, sos_id=blank_id)

        # sos_y_padded: [B, S + 1], start with SOS.
        sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id)

        # decoder_out: [B, S + 1, decoder_dim]
        decoder_out = self.decoder(sos_y_padded)

        # Note: y does not start with SOS
        # y_padded : [B, S]
        y_padded = y.pad(mode="constant", padding_value=0)

        y_padded = y_padded.to(torch.int64)
        boundary = torch.zeros(
            (encoder_out.size(0), 4),
            dtype=torch.int64,
            device=encoder_out.device,
        )
        boundary[:, 2] = y_lens
        boundary[:, 3] = encoder_out_lens

        lm = self.simple_lm_proj(decoder_out)
        am = self.simple_am_proj(encoder_out)

        # if self.training and random.random() < 0.25:
        #    lm = penalize_abs_values_gt(lm, 100.0, 1.0e-04)
        # if self.training and random.random() < 0.25:
        #    am = penalize_abs_values_gt(am, 30.0, 1.0e-04)

        with torch.amp.autocast('cuda', enabled=False):
            simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
                lm=lm.float(),
                am=am.float(),
                symbols=y_padded,
                termination_symbol=blank_id,
                lm_only_scale=lm_scale,
                am_only_scale=am_scale,
                boundary=boundary,
                reduction="sum",
                return_grad=True,
            )

        # ranges : [B, T, prune_range]
        ranges = k2.get_rnnt_prune_ranges(
            px_grad=px_grad,
            py_grad=py_grad,
            boundary=boundary,
            s_range=prune_range,
        )

        # am_pruned : [B, T, prune_range, encoder_dim]
        # lm_pruned : [B, T, prune_range, decoder_dim]
        am_pruned, lm_pruned = k2.do_rnnt_pruning(
            am=self.joiner.encoder_proj(encoder_out),
            lm=self.joiner.decoder_proj(decoder_out),
            ranges=ranges,
        )

        # logits : [B, T, prune_range, vocab_size]

        # project_input=False since we applied the decoder's input projections
        # prior to do_rnnt_pruning (this is an optimization for speed).
        logits = self.joiner(am_pruned, lm_pruned, project_input=False, lang_emb=lang_emb)

        with torch.amp.autocast('cuda', enabled=False):
            pruned_loss = k2.rnnt_loss_pruned(
                logits=logits.float(),
                symbols=y_padded,
                ranges=ranges,
                termination_symbol=blank_id,
                boundary=boundary,
                reduction="sum",
            )

        return simple_loss, pruned_loss

    def forward(
        self,
        x: torch.Tensor,
        x_lens: torch.Tensor,
        y: k2.RaggedTensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        aux_loss_scale: float = 0.0,
        lang_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
          aux_loss_scale:
             auxiliary-loss scale, for scaling cosine losses in the encoders.
          sc_prob:
             stochastic-depth probability: not a layer skipping probabilty but the probabibilty
             of taking the output of a randomly chosen layer,  instead of the last layer.

        Returns:
          Return the transducer losses, CTC loss, AED loss,
          and consistency-regularization loss in form of
          (simple_loss, pruned_loss, ctc_loss, attention_decoder_loss, cr_loss)

        Note:
           Regarding am_scale & lm_scale, it will make the loss-function one of
           the form:
              lm_scale * lm_probs + am_scale * am_probs +
              (1-lm_scale-am_scale) * combined_probs
        """
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert y.num_axes == 2, y.num_axes

        assert x.size(0) == x_lens.size(0) == y.dim0, (x.shape, x_lens.shape, y.dim0)

        device = x.device

        # Compute encoder outputs
        encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens,
                                                             aux_loss_scale=aux_loss_scale,
                                                             lang_ids=lang_ids)

        # Prepare lang_emb for joiner injection (reuse embedding from forward_encoder path)
        lang_emb = None
        if self.use_lid and lang_ids is not None:
            lang_emb = self.lang_embedding(lang_ids)  # (N, lang_dim)

        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]

        if self.use_transducer:
            # Compute transducer loss
            simple_loss, pruned_loss = self.forward_transducer(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                y=y.to(device),
                y_lens=y_lens,
                prune_range=prune_range,
                am_scale=am_scale,
                lm_scale=lm_scale,
                lang_emb=lang_emb,
            )
        else:
            simple_loss = torch.empty(0)
            pruned_loss = torch.empty(0)

        if self.use_ctc:
            targets = y.values
            ctc_loss = self.forward_ctc(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                targets=targets,
                target_lengths=y_lens,
            )
        else:
            ctc_loss = torch.empty(0)

        if self.use_attention_decoder:
            attention_decoder_loss = self.attention_decoder.calc_att_loss(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                ys=y.to(device),
                ys_lens=y_lens.to(device),
            )
        else:
            attention_decoder_loss = torch.empty(0)

        if self.use_lid_head:
            lid_loss = self._compute_lid_loss(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                lang_ids=lang_ids,
            )
        else:
            lid_loss = torch.empty(0)

        return simple_loss, pruned_loss, ctc_loss, attention_decoder_loss, lid_loss

    def _compute_lid_loss(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        lang_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Masked mean-pool encoder output, classify language, return CE loss.

        ``lang_ids`` are injection ids: ``0..N-1`` head langs, ``N`` = <lang_other>,
        ``N+1`` = <lang_auto>. The auto samples have no real language target, so
        they are excluded from the CE loss. Head ids and <lang_other> map
        one-to-one to the output lang token space (0..N).
        """
        assert lang_ids is not None
        mask = make_pad_mask(encoder_out_lens, max_len=encoder_out.size(1))  # (N, T)
        valid = (~mask).unsqueeze(-1).to(encoder_out.dtype)  # (N, T, 1)
        pooled = (encoder_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)  # (N, C)
        lid_logits = self.lid_head(pooled)  # (N, num_langs + 1)

        auto_id = self.num_langs + 1
        keep = lang_ids != auto_id
        if not keep.any():
            return torch.zeros((), device=encoder_out.device, dtype=lid_logits.dtype)
        return torch.nn.functional.cross_entropy(
            lid_logits[keep], lang_ids[keep].long(), reduction="sum"
        )
