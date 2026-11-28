import zipfile

import numpy as np

from logtriage.semantic import TemplateEmbedder, load_word_vectors, template_words


def test_template_words_splits_names_and_drops_variables():
    assert template_words("writeBlock <*> received exception java.io.IOException: No route") == [
        "write", "block", "received", "exception", "java", "io", "io", "exception", "no", "route"]
    assert template_words("BLOCK* ask <*> to replicate <*> to datanode(s)") == [
        "block", "ask", "to", "replicate", "to", "datanode"]


def _vectors():
    rng = np.random.default_rng(0)
    words = ["write", "block", "received", "exception", "deleting", "file", "timeout", "verification", "succeeded"]
    return {w: rng.normal(size=8).astype(np.float32) for w in words}


def test_similar_templates_get_similar_vectors():
    templates = ["writeBlock <*> received exception timeout", "writeBlock <*> received exception <*>",
                 "Deleting block <*> file <*>", "Verification succeeded for <*>"]
    X = TemplateEmbedder(_vectors()).fit(templates).transform(templates)
    assert X.shape == (4, 8)
    assert np.allclose(np.linalg.norm(X, axis=1), 1)
    sim = X @ X.T
    assert sim[0, 1] > sim[0, 2] and sim[0, 1] > sim[0, 3]


def test_unseen_and_unknown_words():
    emb = TemplateEmbedder(_vectors()).fit(["Deleting block <*> file <*>"])
    assert emb.missing_words(["Deleting blokc"]) == ["blokc"]
    assert np.linalg.norm(emb.embed("writeBlock received timeout")) > 0  # unseen template still embeds
    assert not emb.embed("zzz qqq").any()                                  # no known words -> zeros


def test_load_word_vectors_from_zip(tmp_path):
    path = tmp_path / "v.vec.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("v.vec", "3 2\nblock 1 2\nfile 3 4\nother 5 6\n")
    wv = load_word_vectors(path, ["block", "file"])
    assert set(wv) == {"block", "file"} and wv["file"].tolist() == [3, 4]
