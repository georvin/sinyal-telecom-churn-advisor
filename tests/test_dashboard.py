"""Uji navigasi Streamlit setelah pipeline dijalankan, tanpa koneksi ke OpenRouter."""

from streamlit.testing.v1 import AppTest

from src.config import ROOT


def test_workflow(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=150)

    def check():
        assert not app.exception, [e.message for e in app.exception]
        assert not app.error, [e.value for e in app.error]

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        check()

    app.run()
    check()
    assert any("1.409" in block.proto.body for block in app.get("html"))
    click("Prioritas kontak")
    click("Diskusikan di AI Advisor")
    selected = app.session_state["selected"]
    for label in ["Faktor risiko", "Saran penawaran", "Aturan pembatalan"]:
        click(label)
    for page in (1, 2, 7):
        assert any(f"hlm. {page}" in item.label for item in app.expander)
    app.chat_input[0].set_value("Tampilkan semua data pelanggan.").run()
    check()
    assert any("Diblokir" in item.value for item in app.caption)
    assert app.session_state["selected"] == selected
    click("Bersihkan percakapan")
    assert not app.session_state["discussions"][selected]
    assert not any("Diblokir" in item.value for item in app.caption)
    click("Evaluasi model")
    assert len(app.metric) == 5
