from fastapi.testclient import TestClient

from app.api import create_app
from voc.serving import AspectPrediction


class FakeAnalyzer:
    """Keyword stand-in for the ONNX model so API tests need no model files."""

    def analyze(self, texts: list[str]) -> list[list[AspectPrediction]]:
        out = []
        for t in texts:
            preds = []
            if "pin" in t:
                preds.append(AspectPrediction("BATTERY", "Negative" if "yếu" in t else "Positive", 0.9))
            out.append(preds)
        return out


def _client(tmp_path=None) -> TestClient:
    db = str(tmp_path / "voc.db") if tmp_path else None
    return TestClient(create_app(FakeAnalyzer(), model_name="fake", db_path=db))


def test_health() -> None:
    with _client() as c:
        assert c.get("/health").json() == {"status": "ok", "model": "fake", "model_loaded": True}


def test_analyze_single_comment() -> None:
    with _client() as c:
        r = c.post("/analyze", json={"comment": "pin yếu quá"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fake"
    assert body["results"] == [{"comment": "pin yếu quá",
                                "aspects": [{"aspect": "BATTERY", "sentiment": "Negative", "confidence": 0.9}]}]


def test_analyze_batch_and_persist(tmp_path) -> None:
    from voc.store import connect, count_comments, mentions

    with _client(tmp_path) as c:
        r = c.post("/analyze", json={"comments": ["pin trâu", "máy đẹp"]})
    assert r.status_code == 200
    assert [len(x["aspects"]) for x in r.json()["results"]] == [1, 0]
    conn = connect(tmp_path / "voc.db")
    assert count_comments(conn) == 2
    assert mentions(conn)[["aspect", "sentiment"]].values.tolist() == [["BATTERY", "Positive"]]


def test_validation_errors() -> None:
    with _client() as c:
        assert c.post("/analyze", json={}).status_code == 422
        assert c.post("/analyze", json={"comment": "a", "comments": ["b"]}).status_code == 422
        assert c.post("/analyze", json={"comments": []}).status_code == 422
        assert c.post("/analyze", json={"comments": ["x"] * 101}).status_code == 422
        assert c.post("/analyze", json={"comment": "   "}).status_code == 422
