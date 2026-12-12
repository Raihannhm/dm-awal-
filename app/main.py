"""Web app lokal HOSR (Gradio). Jalankan: python app/main.py"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from app.explain import ShapExplainer  # noqa: E402
from app.formatting import format_result  # noqa: E402
from app.inference import HosrEngine, ImageInputError  # noqa: E402


def build_demo(engine):
    explainer = ShapExplainer(engine)

    def classify(image_path):
        if not image_path:
            raise gr.Error("Unggah satu gambar terlebih dahulu.")
        try:
            record, preview = engine.predict_file(image_path)
        except ImageInputError as exc:
            raise gr.Error(str(exc)) from exc
        result = format_result(record, engine.runtime)
        return preview, result["label"], result["level"], result["path"], result["details"]

    def explain(image_path, max_evals):
        if not image_path:
            raise gr.Error("Unggah satu gambar terlebih dahulu.")
        try:
            result = explainer.explain_path(image_path, max_evals=int(max_evals))
        except ImageInputError as exc:
            raise gr.Error(str(exc)) from exc
        return result["heatmap"], result["description"]

    with gr.Blocks(title="HOSR - Klasifikasi Hewan") as demo:
        gr.Markdown(
            "# HOSR — Klasifikasi Hewan\n"
            "Unggah satu gambar. Hasil dapat berupa **Spesies**, **Kelompok**, "
            "**Hewan**, atau **Non-Hewan**. Non-Hewan dapat berasal dari pipeline "
            "atau gerbang hewan zero-shot CLIP.\n\n"
            "Aplikasi ini menampilkan jarak dan kesepakatan tetangga, bukan "
            "probabilitas atau confidence model."
        )
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="filepath", label="Unggah gambar")
                submit = gr.Button("Klasifikasi", variant="primary")
                clear = gr.ClearButton([image_in])
            with gr.Column():
                preview = gr.Image(label="Pratinjau", interactive=False)
                label_out = gr.Textbox(label="Hasil", interactive=False)
                level_out = gr.Textbox(label="Level", interactive=False)
                path_out = gr.Textbox(label="Jalur taksonomi", interactive=False)
                details_out = gr.Markdown(label="Rincian")

        submit.click(classify, inputs=image_in,
                     outputs=[preview, label_out, level_out, path_out, details_out])

        gr.Markdown(
            "### Penjelasan SHAP (opsional)\n"
            "Tombol ini terpisah dari prediksi. Klik **Jelaskan** untuk menghitung "
            "kontribusi piksel terhadap skor keputusan level tersebut. "
            "`max_evals` kecil = lebih cepat tetapi lebih kasar.")
        with gr.Row():
            with gr.Column():
                max_evals = gr.Number(value=50, precision=0, minimum=5, maximum=1000,
                                      label="max_evals SHAP")
                explain_btn = gr.Button("Jelaskan")
            with gr.Column():
                shap_out = gr.Image(label="Heatmap SHAP", interactive=False)
                shap_desc = gr.Markdown()

        explain_btn.click(explain, inputs=[image_in, max_evals],
                          outputs=[shap_out, shap_desc])
        clear.click(lambda: (None, None, None, None, None, None, None), outputs=[
            preview, label_out, level_out, path_out, details_out, shap_out, shap_desc])
    return demo


def main():
    print("Memuat runtime dan backbone (sekali saat startup)...")
    engine = HosrEngine()
    demo = build_demo(engine)
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
