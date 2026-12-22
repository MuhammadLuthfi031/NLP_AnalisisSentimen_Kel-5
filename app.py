import json, re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pemantau Sentimen Ulasan", page_icon="🛒")


@st.cache_resource
def muat():
    paket = joblib.load("model_terbaik.pkl")
    with open("kamus_normalisasi.json", encoding="utf-8") as f:
        kamus = json.load(f)
    assert paket["kolom"] == "text_ringan", "Model harus dilatih dengan text_ringan"
    return paket["model"], kamus


model, KAMUS = muat()


def praproses(teks):
    """Sama dengan text_ringan di Notebook 02."""
    t = str(teks).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"([a-z])\1{2,}", r"\1", t)
    return " ".join(KAMUS.get(w, w) for w in t.split())


def prediksi(daftar):
    bersih = [praproses(t) for t in daftar]
    X = model.named_steps["tfidf"].transform(bersih)
    clf = model.named_steps["clf"]
    label = clf.predict(X)
    yakin = clf.predict_proba(X).max(axis=1)
    hasil = pd.DataFrame({"ulasan": daftar, "sentimen": label, "keyakinan": yakin.round(3)})
    kosong = X.getnnz(axis=1) == 0  # tidak ada kata yang dikenal model
    hasil.loc[kosong, "sentimen"] = "Tidak dapat dinilai"
    hasil.loc[kosong, "keyakinan"] = None
    return hasil


def kata_berpengaruh(n=10):
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    skor = pd.Series(clf.coef_[0], index=vec.get_feature_names_out()).sort_values()
    return list(skor.tail(n).index[::-1]), list(skor.head(n).index)


st.title("🛒 Pemantau Sentimen Ulasan Produk")
st.caption("TF-IDF + Logistic Regression. Hasil berupa perkiraan dan bisa keliru.")

satu, banyak = st.tabs(["Satu ulasan", "Unggah banyak ulasan"])

with satu:
    teks = st.text_area("Tulis ulasan")
    if st.button("Analisis"):
        if not teks.strip():
            st.warning("Ulasan masih kosong.")
        else:
            h = prediksi([teks]).iloc[0]
            if h["sentimen"] == "Tidak dapat dinilai":
                st.warning("Tidak ada kata yang dikenal model.")
            else:
                st.metric("Sentimen", h["sentimen"],
                          f"keyakinan {h['keyakinan']:.0%}", delta_color="off")

with banyak:
    berkas = st.file_uploader("Berkas CSV", type="csv")
    if berkas:
        try:
            df = pd.read_csv(berkas)
        except Exception as e:
            st.error(f"Berkas tidak bisa dibaca. Simpan sebagai CSV UTF-8. ({e})")
            st.stop()
        kolom = st.selectbox("Kolom berisi ulasan", df.columns)
        data = df[kolom].dropna().astype(str)
        data = data[data.str.strip() != ""].tolist()
        if not data:
            st.warning("Kolom tersebut kosong.")
            st.stop()
        hasil = prediksi(data)
        jumlah = hasil["sentimen"].value_counts()
        for col, nama in zip(st.columns(3), ("Positive", "Negative", "Tidak dapat dinilai")):
            n = int(jumlah.get(nama, 0))
            col.metric(nama, n, f"{n / len(hasil):.0%}", delta_color="off")
        st.bar_chart(jumlah)
        st.dataframe(hasil)
        st.download_button("Unduh hasil", hasil.to_csv(index=False),
                           "hasil_sentimen.csv", "text/csv")

st.subheader("Kata paling berpengaruh pada model")
pos, neg = kata_berpengaruh()
a, b = st.columns(2)
a.write("**Positif**")
a.write(", ".join(pos))
b.write("**Negatif**")
b.write(", ".join(neg))