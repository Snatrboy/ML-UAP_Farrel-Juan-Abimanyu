# SatelliteLens — Panduan Instalasi dan Deployment Final

Versi Streamlit untuk repository utama UAP Machine Learning. Model dan fitur sama dengan versi yang telah diuji. Tidak perlu training ulang dan tidak perlu menjalankan Flask terpisah.

## A. Jalankan ZIP secara lokal

1. Ekstrak ZIP ke folder baru `SatelliteLens_Final`. Jangan menimpa versi yang telah berhasil.
2. Buka Terminal di folder tersebut:

   ```bash
   cd ~/Downloads/SatelliteLens_Final
   ls -a
   ```

3. Salin empat file model asli dari folder Streamlit yang sudah berjalan. Contoh pada macOS:

   ```bash
   cp ~/Downloads/SatelliteLens_Streamlit/models/{MobileNetV2.keras,EfficientNetB0.keras,ResNet50.keras,model_metadata.json} models/
   ls -lh models/
   ```

   Sesuaikan path sumber. Alternatifnya unduh dari Google Drive: `MyDrive/SatelliteLens/runs/6d27eefb03d71058/models/`. Gunakan file yang sama dengan deployment yang telah berhasil. Model asli tidak ikut ZIP ini. Jangan mengganti checksum atau metadata.

4. Instal menggunakan salah satu metode berikut.

### Opsi 1 — pip + venv (macOS/Linux)

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.port 8501
```

Gunakan versi Python kompatibel yang sudah terpasang. Python 3.11 direkomendasikan; 3.12–3.13 bergantung ketersediaan wheel TensorFlow.

### Opsi 2 — pip + venv (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.port 8501
```

Jika aktivasi diblokir, gunakan `.\.venv\Scripts\python.exe` sebagai pengganti command `python`.

### Opsi 3 — PDM

Instal PDM melalui `brew install pdm` (Mac) atau `pipx install pdm` (jika pipx sudah tersedia). Jalankan:

```bash
pdm --version
pdm config python.use_venv true
pdm use -f 3.11
pdm install
pdm run python -m streamlit run streamlit_app.py --server.port 8501
```

Buka http://localhost:8501. Jika port penuh, gunakan 8502. Hentikan server dengan Ctrl+C. Jangan menyalin folder .venv milik proyek lain.

## B. Push proyek ke GitHub utama

Repository utama sudah ada: https://github.com/Snatrboy/ML-UAP_Farrel-Juan-Abimanyu. Jangan membuat repository kedua dan jangan melakukan force push.

Bila sudah punya clone utama, gunakan clone tersebut setelah memastikan perubahan lokal yang penting dicadangkan. Jika belum, dari Downloads:

```bash
cd ~/Downloads
git clone https://github.com/Snatrboy/ML-UAP_Farrel-Juan-Abimanyu.git
cd ML-UAP_Farrel-Juan-Abimanyu
git status
git switch -c streamlit-final
```

Salin isi folder ZIP ke dalam clone utama, bukan seluruh folder ZIP yang bersarang. Contoh macOS/Linux (pastikan model sudah disalin ke folder ZIP pada bagian A):

```bash
rsync -av \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.DS_Store' \
  --exclude='secrets.toml' \
  --exclude='.env' \
  ~/Downloads/SatelliteLens_Final/ ./
```

Jangan menambahkan virtual environment, dataset lengkap, checkpoint training, token atau secrets. Periksa `git status` dan `ls -lh models/`. Jika ada file lama yang tidak diperlukan, tinjau dan hapus secara manual; rsync di atas tidak menghapus file.

### File model untuk deployment

Model asli dikecualikan secara default oleh .gitignore. Jika Anda berwenang membagikan bobot model dan menyetujui aksesnya pada visibility repo utama, tambahkan hanya export inference dan metadata. Periksa batas ukuran individual GitHub 100 MiB terlebih dahulu:

```bash
python3 -c "from pathlib import Path; print([(p.name, round(p.stat().st_size/1024**2,2)) for p in Path('models').glob('*.keras')])"
git add .
git add -f models/MobileNetV2.keras models/EfficientNetB0.keras models/ResNet50.keras models/model_metadata.json
git status
git commit -m "Finalize SatelliteLens Streamlit application"
git push -u origin streamlit-final
```

Jika ada file di atas batas, jangan push file tersebut; gunakan penyimpanan model yang diizinkan dan pastikan app dapat memuatnya. ZIP ini tidak mengasumsikan URL download atau kredensial eksternal.

Di GitHub buat Pull Request: base `main`, compare `streamlit-final`. Tinjau file, kemudian merge. Jika login diperlukan, gunakan credential manager atau `gh auth login`. Tidak perlu memasukkan token ke README.

## C. Deploy dari repository utama

1. Buka https://share.streamlit.io dan sign in dengan GitHub.
2. Pilih create app.
3. Repository: `Snatrboy/ML-UAP_Farrel-Juan-Abimanyu`.
4. Branch: `main`.
5. Main file path: `streamlit_app.py`.
6. Advanced settings: Python 3.11 jika tersedia, atau versi yang kompatibel.
7. Pilih app URL yang tersedia dan Deploy. Dependencies otomatis dari requirements.txt.
8. Setelah berjalan, uji prediksi semua model, Grad-CAM, batch dan CSV di perangkat lain. Pastikan penguji dapat mengakses. Jangan menonaktifkan deployment lama sampai deployment utama berhasil.
9. Ganti kedua baris Live demo di README dengan link HTTPS yang benar. Lengkapi nama/NIM anggota dan commit perubahan, lalu isi spreadsheet pengumpulan.

Dokumentasi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## D. Checklist sebelum pengumpulan

- [ ] Semua model tampil 3/3 ready dan dapat menghasilkan prediksi nyata.
- [ ] Single test: contoh dataset, JPG, PNG, WebP, upload, drag/drop dan pergantian model berfungsi.
- [ ] Grad-CAM: test pada ketiga arsitektur.
- [ ] Batch: multi-image dan ZIP, distribusi, filter, error handling dan CSV.
- [ ] Models: comparison, classification report, confusion matrix, error analysis dan Grad-CAM recorded.
- [ ] Dataset: empat kategori dan split sesuai notebook.
- [ ] Notebook berisi output lengkap dan konsisten dengan run 6d27eefb03d71058.
- [ ] README menampilkan link dataset, instalasi, analisis hasil, identitas anggota dan live demo.
- [ ] Website final dapat diakses penguji dari perangkat lain.

External batch dapat digunakan untuk menguji aplikasi, tetapi hasil evaluasi eksternal tidak ditempatkan di website. Mean confidence bukan akurasi. Jangan melatih ulang model jika tidak diperlukan.

## E. Troubleshooting

| Masalah | Solusi |
|---|---|
| ModuleNotFoundError | Aktifkan environment yang benar, instal requirements.txt |
| 0/3 files ready | Pastikan empat file asli dalam models/ |
| Model ready tetapi gagal predict | Periksa log, versi TF, checksum, dan RAM |
| Gambar/plot hilang | Jalankan dari root, periksa static/ dan .streamlit/config.toml |
| Port sudah digunakan | Gunakan --server.port 8502 |
| Cloud memory error | Kurangi ukuran/jumlah file batch, periksa log |
| Font/ikon tidak tampil | Periksa koneksi ke CDN; font fallback tetap tersedia |
| Repo clone tanpa bobot | Dapatkan empat file dari pemilik proyek |

Untuk unit test: `python -m unittest discover -s tests -v` atau `pdm run python -m unittest discover -s tests -v`.
