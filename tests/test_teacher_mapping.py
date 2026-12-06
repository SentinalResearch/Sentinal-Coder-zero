import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the donor on GPU")


def test_student_and_teacher_tokens_are_the_same_text():
    import numpy as np
    from tokenizers import Tokenizer

    from sentinal import paths

    vd = paths.TRANSPLANT / "Qwen2.5-Coder-1.5B-vocab49152"
    s_tok = Tokenizer.from_file(str(vd / "tokenizer.json"))
    t_tok = Tokenizer.from_file(str(paths.donor("Qwen2.5-Coder-1.5B") / "tokenizer.json"))
    kept = torch.load(vd / "kept_old_ids.pt")
    corpus = np.memmap(paths.DATA_ROOT / "fit" / "corpus_v0_student.bin", dtype=np.uint32, mode="r")
    ids = torch.from_numpy(corpus[1_000_000:1_002_000].astype(np.int64))
    s_text = s_tok.decode(ids.tolist(), skip_special_tokens=False)
    t_text = t_tok.decode(kept[ids].tolist(), skip_special_tokens=False)
    assert s_text == t_text


def test_teacher_restricted_logits_match_full_head():
    import torch.nn.functional as F

    from sentinal import paths
    from sentinal.train.teacher import Teacher

    vd = paths.TRANSPLANT / "Qwen2.5-Coder-1.5B-vocab49152"
    kept = torch.load(vd / "kept_old_ids.pt")
    t = Teacher("Qwen2.5-Coder-1.5B", kept, "cuda:0")
    assert t.model.config.tie_word_embeddings, "this check relies on head == embedding matrix"
    ids = torch.randint(0, len(kept), (1, 64), device="cuda:0")
    with torch.no_grad():
        h = t.model.model(input_ids=t.kept[ids]).last_hidden_state
        full = F.linear(h, t.model.model.embed_tokens.weight)  # all 151,936 logits
    torch.testing.assert_close(
        t.logits(ids).float(), full[..., t.kept].float(), atol=0.1, rtol=0.02
    )
