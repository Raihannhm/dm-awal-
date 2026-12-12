"""Format hasil prediksi HOSR untuk tampilan web (tanpa memuat model)."""
import math

LEVEL_LABELS = {
    "leaf": "Spesies",
    "sub_cluster": "Kelompok",
    "root": "Hewan",
    "out_of_domain": "Non-Hewan",
}


def level_label(level):
    return LEVEL_LABELS.get(level, "Tidak diketahui")


def _is_nan(value):
    return value is None or (isinstance(value, (int, float)) and math.isnan(value))


def _fmt(value, digits=4):
    return "-" if _is_nan(value) else f"{float(value):.{digits}f}"


def format_route_agreement(share, k):
    """Kesepakatan tetangga dari route_share; NaN/None ditampilkan '-'."""
    if _is_nan(share):
        return "-"
    share = float(share)
    k = int(k)
    neighbors = max(0, min(k, int(round(share * k))))
    return f"{neighbors} dari {k} ({share:.0%})"


def leaf_similarity(distance, threshold):
    """Skor kedekatan sederhana: 1 - jarak/threshold, dijepit ke [0, 1]."""
    if _is_nan(distance) or _is_nan(threshold) or float(threshold) <= 0:
        return None
    return max(0.0, min(1.0, 1.0 - float(distance) / float(threshold)))


def taxonomy_path_names(path, taxonomy):
    return [taxonomy.nodes[int(node_id)].label for node_id in path]


def format_result(record, runtime):
    """Kembalikan dict siap tampil: label, level, jalur nama, dan rincian Markdown."""
    level = record.get("level", "")
    prediction = record.get("prediction", "-")
    path = taxonomy_path_names(record.get("path", []), runtime["taxonomy"])
    path_text = " → ".join(path) if path else "—"
    nearest = record.get("nearest_leaf", "-")
    nearest_distance = _fmt(record.get("nearest_leaf_distance"))

    if level == "leaf":
        distance = record.get("distance")
        threshold = record.get("threshold")
        score = leaf_similarity(distance, threshold)
        score_text = "-" if score is None else f"{score:.3f}"
        details = "\n".join([
            f"- Jarak ke bank kelas **{nearest}**: {_fmt(distance)}",
            f"- Threshold kelas **{nearest}**: {_fmt(threshold)}",
            f"- **Skor kedekatan = 1 − jarak / threshold = {score_text}** "
            "(rentang 0–1; hanya ringkasan jarak, bukan probabilitas).",
        ])
    elif level == "sub_cluster":
        share = record.get("route_share")
        details = "\n".join([
            f"- Label kelompok **{prediction}** dipilih karena porsi suara tetangga "
            "terdekat mencapai ambang kelompok.",
            f"- **Kesepakatan tetangga = {format_route_agreement(share, runtime['route_k'])}** "
            "dari porsi suara tetangga terdekat.",
            f"- Jarak ke bank kelas terdekat (**{nearest}**): {_fmt(record.get('distance'))} "
            f"(threshold {_fmt(record.get('threshold'))}).",
            f"- Spesies terdekat hanya informasi, bukan hasil: **{nearest}** "
            f"(jarak {nearest_distance}).",
        ])
    elif level == "root":
        details = "\n".join([
            "- Tidak lolos threshold spesies terdekat, sehingga tidak disebut sebagai spesies.",
            "- Tidak ada kelompok taksonomi yang mencapai kesepakatan tetangga yang cukup, "
            "sehingga hasil dinaikkan ke tingkat **Hewan**.",
            f"- Jarak ke bank kelas terdekat (**{nearest}**): {_fmt(record.get('distance'))} "
            f"(threshold {_fmt(record.get('threshold'))}).",
            f"- Spesies terdekat hanya informasi, bukan hasil: **{nearest}** "
            f"(jarak {nearest_distance}).",
        ])
    elif level == "out_of_domain" and record.get("animal_gate_reject"):
        lines = [
            "- Gerbang hewan zero-shot (CLIP ViT-B/16) menilai gambar ini lebih "
            "mirip **non-hewan** daripada hewan, sehingga ditolak sebagai Non-Hewan.",
            f"- Margin hewan - non-hewan: {_fmt(record.get('animal_margin'))} "
            f"(ambang {_fmt(record.get('animal_gate_threshold'))}).",
        ]
        if record.get("rejection_source") == "pipeline+gate":
            lines.append(
                f"- Pipeline juga menolak lewat jarak root: {_fmt(record.get('distance'))} "
                f"(threshold {_fmt(record.get('threshold'))}).")
        lines.append(
            f"- Spesies terdekat hanya informasi, bukan hasil: **{nearest}** "
            f"(jarak {nearest_distance}).")
        details = "\n".join(lines)
    elif level == "out_of_domain":
        details = "\n".join([
            "- Jarak ke pusat seluruh kelas hewan melebihi threshold Non-Hewan, "
            "sehingga gambar ditolak sebagai **Non-Hewan**.",
            f"- Jarak ke pusat kelas hewan: {_fmt(record.get('distance'))} "
            f"(threshold {_fmt(record.get('threshold'))}).",
            f"- Spesies terdekat hanya informasi, bukan hasil: **{nearest}** "
            f"(jarak {nearest_distance}).",
        ])
    else:
        details = "- Level hasil tidak dikenali."

    return {
        "label": str(prediction),
        "level": level_label(level),
        "path": path_text,
        "details": details,
    }
