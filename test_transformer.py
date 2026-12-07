import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import XLMRobertaConfig, XLMRobertaModel

from export_transformer import DeploymentEncoder, Int8Embedding, export_bundle
from train_transformer_cv import FineTunedTop
from transformer_runtime import padded_batch, tokenize_texts


class TransformerTests(unittest.TestCase):
    def test_unicode_truncation_and_valid_bos_mask(self):
        vocab = {"<s>":0, "<pad>":1, "</s>":2, "<unk>":3, "caf\u00e9":4, **{f"w{i}":i+5 for i in range(16)}}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        a = tokenize_texts(tokenizer, ["cafe\u0301\r\n", " ".join(f"w{i}" for i in range(16))], maximum=10)
        self.assertEqual(a[0], [0,4,2])
        self.assertEqual(a[1], [0,5,6,7,2,17,18,19,20,2])
        ids, mask = padded_batch(a)
        self.assertEqual(mask[0,0],1); self.assertEqual(mask[0,3],0); self.assertEqual(ids[0,3],1)

    def test_cached_prefix_matches_full_encoder_and_padding(self):
        config = XLMRobertaConfig(vocab_size=256, hidden_size=12, num_attention_heads=3, intermediate_size=24, num_hidden_layers=2, max_position_embeddings=32, pad_token_id=1)
        config._attn_implementation = "eager"
        backbone = XLMRobertaModel(config, add_pooling_layer=False).eval()
        top = FineTunedTop(copy.deepcopy(backbone.encoder.layer[-1]), width=12).eval()
        ids = torch.tensor([[0,4,8,2], [0,3,2,1]]); mask=ids.ne(1).long()
        with torch.inference_mode():
            prefix = backbone(ids, attention_mask=mask, output_hidden_states=True).hidden_states[-2]
            expected = top(prefix, mask)
            deployment = DeploymentEncoder(backbone, top).eval()
            torch.testing.assert_close(deployment(ids,mask),expected)
            torch.testing.assert_close(deployment(ids[:1,:],mask[:1,:]), expected[:1])

    def test_embedding_quantization_and_dynamic_onnx(self):
        import onnxruntime as ort
        torch.set_num_threads(1)
        config = XLMRobertaConfig(vocab_size=256, hidden_size=12, num_attention_heads=3, intermediate_size=24, num_hidden_layers=2, max_position_embeddings=32, pad_token_id=1)
        config._attn_implementation = "eager"
        backbone=XLMRobertaModel(config,add_pooling_layer=False).eval()
        embedding=backbone.embeddings.word_embeddings
        quantized=Int8Embedding(embedding)
        ids=torch.tensor([[0,4,8,2],[0,3,2,1]]); mask=ids.ne(1).long()
        error=(quantized(ids)-embedding(ids)).abs()
        self.assertLess(float(error.detach().max()),float(quantized.scales.max())*.51+1e-7)
        backbone.embeddings.word_embeddings=quantized
        model=DeploymentEncoder(backbone,FineTunedTop(copy.deepcopy(backbone.encoder.layer[-1]),width=12)).eval()
        with tempfile.TemporaryDirectory() as temporary:
            export_bundle(model,Path(temporary))
            session=ort.InferenceSession(str(Path(temporary)/'model.onnx'),providers=['CPUExecutionProvider'])
            for values in (ids,torch.tensor([[0,4,2]])):
                attention=values.ne(1).long()
                actual=session.run(None,{'input_ids':values.numpy(),'attention_mask':attention.numpy()})[0]
                with torch.inference_mode(): expected=model(values,attention).numpy()
                np.testing.assert_allclose(actual,expected,atol=.03,rtol=.03)


if __name__=='__main__': unittest.main()
