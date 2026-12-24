"""Verifikasi Kasus 1 (Skrining TBC) dan Kasus 2 (Naive Bayes).
Tyara Ayuliansyah - 105841119524
Hanya memakai Python standar, tanpa library tambahan.
"""

TOTAL = 2000
SENSITIVITAS = 0.90
FPR = 0.10

# Kasus 2: jumlah pasien tiap kelas dan jumlah yang menjawab "Ya"
PASIEN = {"Tifus": 60, "Infeksi Virus": 140}
GEJALA_YA = {
    "Tifus": {"Demam": 48, "Lidah Kotor": 42, "Mual": 36},
    "Infeksi Virus": {"Demam": 28, "Lidah Kotor": 14, "Mual": 70},
}


def skrining(nama, prevalensi):
    sakit = round(TOTAL * prevalensi)
    sehat = TOTAL - sakit
    tp = round(sakit * SENSITIVITAS)
    fn = sakit - tp
    fp = round(sehat * FPR)
    tn = sehat - fp

    p_positif = SENSITIVITAS * prevalensi + FPR * (1 - prevalensi)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    metrik = {
        "P(+)": p_positif,
        "P(S|+)": SENSITIVITAS * prevalensi / p_positif,
        "Accuracy": (tp + tn) / TOTAL,
        "Precision": precision,
        "Recall": recall,
        "Specificity": tn / (tn + fp),
        "NPV": tn / (tn + fn),
        "F1-Score": 2 * precision * recall / (precision + recall),
    }

    print(f"\n=== {nama} (prevalensi {prevalensi:.0%}) ===")
    print(f"{'':12}{'Sakit':>8}{'Sehat':>8}{'Total':>8}")
    print(f"{'AI Positif':12}{tp:>8}{fp:>8}{tp + fp:>8}")
    print(f"{'AI Negatif':12}{fn:>8}{tn:>8}{fn + tn:>8}")
    print(f"{'Total':12}{sakit:>8}{sehat:>8}{TOTAL:>8}")
    for label, nilai in metrik.items():
        print(f"{label:12}: {nilai:.4f} ({nilai:.2%})")


def naive_bayes(nama, gejala):
    total = sum(PASIEN.values())
    skor = {}
    for kelas, jumlah in PASIEN.items():
        hasil = jumlah / total  # prior
        for g, ada in gejala.items():
            p_ya = GEJALA_YA[kelas][g] / jumlah
            hasil *= p_ya if ada else 1 - p_ya
        skor[kelas] = hasil
    evidence = sum(skor.values())
    posterior = {k: v / evidence for k, v in skor.items()}

    print(f"\n=== {nama} ===")
    print("Gejala:", ", ".join(f"{g}={'Ya' if a else 'Tidak'}" for g, a in gejala.items()))
    for k in skor:
        print(f"{k:14} skor = {skor[k]:.4f}  posterior = {posterior[k]:.2%}")
    print(f"Evidence P(X) = {evidence:.4f}")
    print("Kesimpulan diagnosis:", max(posterior, key=posterior.get))


if __name__ == "__main__":
    skrining("Klinik Umum", 0.05)
    skrining("Daerah Endemis", 0.25)
    naive_bayes("Pasien A", {"Demam": True, "Lidah Kotor": False, "Mual": True})
    naive_bayes("Pasien B", {"Demam": True, "Lidah Kotor": True, "Mual": False})