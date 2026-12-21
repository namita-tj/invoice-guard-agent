"""Storage backends, with a fake bucket (no cloud calls)."""

from src.storage import GcsStorage, LocalStorage, get_storage


class FakeBlob:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def upload_from_string(self, data, content_type=None):
        self.store[self.name] = data

    def exists(self):
        return self.name in self.store

    def download_as_text(self, encoding="utf-8"):
        return self.store[self.name]


class FakeClient:
    def __init__(self):
        self.objects = {}

    def bucket(self, name):
        self.bucket_name = name
        client = self

        class Bucket:
            def blob(self, blob_name):
                return FakeBlob(client.objects, blob_name)

        return Bucket()


def test_gcs_object_names_and_round_trip():
    client = FakeClient()
    store = GcsStorage("b", client=client)
    store.save_upload("abc", "inv.pdf", b"%PDF")
    store.save_result("abc", '{"id": "abc"}')
    assert set(client.objects) == {"abc/inv.pdf", "abc/result.json"}
    assert store.load_result("abc") == '{"id": "abc"}'
    assert store.load_result("missing") is None


def test_local_round_trip(tmp_path):
    store = LocalStorage(tmp_path)
    store.save_upload("abc", "inv.pdf", b"%PDF")
    store.save_result("abc", "{}")
    assert (tmp_path / "abc" / "inv.pdf").read_bytes() == b"%PDF"
    assert store.load_result("abc") == "{}" and store.load_result("nope") is None


def test_bucket_env_selects_gcs(monkeypatch, tmp_path):
    monkeypatch.setenv("IDP_API_DIR", str(tmp_path))
    monkeypatch.delenv("IDP_GCS_BUCKET", raising=False)
    assert isinstance(get_storage(), LocalStorage)
    monkeypatch.setattr("src.storage.GcsStorage", lambda bucket: ("gcs", bucket))
    monkeypatch.setenv("IDP_GCS_BUCKET", "my-bucket")
    assert get_storage() == ("gcs", "my-bucket")
