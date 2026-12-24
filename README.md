# Passing Network dan Prediksi Link dengan Directed GraphSAGE

## 1. Deskripsi Proyek

Proyek ini membangun jaringan passing sepak bola (*passing network*) dan memprediksi keberadaan hubungan umpan antarpemain menggunakan Directed GraphSAGE. Data yang digunakan berasal dari dataset StatsBomb Football Event Data yang diakses melalui Kaggle, dengan cakupan pertandingan Piala Dunia 2018 dari babak perempat final hingga final.

Prediksi berfokus pada kemungkinan adanya hubungan passing berhasil dari pemain pengirim ke pemain penerima. Model ini merupakan *static link prediction*, bukan prediksi urutan umpan berikutnya secara real-time.

## 2. Dataset

Sumber dataset: [StatsBomb Football Event Data – Kaggle](https://www.kaggle.com/datasets/ekrembayar/statsbomb-football-event-data), yang disediakan oleh Ekrem Bayar. Dataset berisi catatan event pertandingan sepak bola dari StatsBomb.

Penelitian ini tidak menggunakan seluruh pertandingan yang tersedia. Data dibatasi pada delapan pertandingan fase gugur Piala Dunia 2018, mulai dari babak perempat final hingga final, dengan rincian:
- 4 pertandingan perempat final (*quarter-finals*).
- 2 pertandingan semifinal (*semi-finals*).
- 1 pertandingan perebutan tempat ketiga (*third-place match*).
- 1 pertandingan final.

Event passing dari delapan pertandingan tersebut digunakan untuk membentuk jaringan passing. Satu graf mewakili satu tim dalam satu pertandingan. Karena setiap pertandingan melibatkan dua tim, keseluruhan data menghasilkan 16 graf.

## 3. Teknologi

Notebook dijalankan menggunakan Google Colab dengan pustaka utama:
- Python, Pandas, NumPy.
- NetworkX untuk pembentukan dan analisis graf.
- Matplotlib dan Seaborn untuk visualisasi.
- PyTorch dan PyTorch Geometric untuk model GraphSAGE.
- Scikit-learn untuk standardisasi fitur, baseline, dan evaluasi.
- Requests untuk mengambil data StatsBomb.

## 4. Alur Penelitian

### 5.1 Pengambilan dan pembacaan data

Notebook membaca metadata delapan pertandingan, mengambil ID pertandingan, lalu memuat seluruh event ke dalam `events_df`. Setiap event diberi identitas pertandingan agar dapat diproses sesuai tim dan pertandingan asalnya.

### 5.2 Ekstraksi event passing

Fungsi `extract_pass_events()` mengambil event bertipe Pass yang memiliki pemain pengirim dan penerima. Hasilnya disimpan pada `pass_df`.

Passing berhasil ditentukan dari event Pass yang tidak memiliki nilai `outcome`. Event tanpa identitas penerima tidak digunakan karena tidak dapat membentuk pasangan pemain. Informasi `under_pressure` yang kosong tetap disimpan sebagai nilai kosong, bukan dianggap `False`.

### 5.3 Pembentukan roster pemain

`roster_df` berisi pemain Starting XI dan pemain pengganti yang masuk. Setiap pemain diberi kategori posisi:

| Kode | Posisi |
|---:|---|
| 0 | Goalkeeper |
| 1 | Defender |
| 2 | Midfielder |
| 3 | Forward |
| 4 | Unknown |

Roster menjadi dasar pembentukan node, sehingga pemain tetap masuk ke graf walaupun tidak tercatat melakukan successful pass.

### 5.4 Pembentukan passing network

Passing berhasil disimpan dalam `successful_passes`, kemudian dibentuk menjadi graf berarah dan berbobot menggunakan NetworkX.

- **Node:** pemain.
- **Directed edge:** successful pass dari pemain pengirim ke pemain penerima.
- **Edge weight:** jumlah successful pass pada pasangan pemain tersebut.

Hasil pembentukan graf disimpan pada `graphs`. Ringkasan graf dan informasi node serta edge disimpan pada `graph_summary_df`, `node_features_df`, dan `edge_features_df`.

### 5.5 EDA dan ENA

Analisis dilakukan untuk memahami ukuran, kepadatan, kualitas, dan pola hubungan pada graf.

Pemeriksaan meliputi jumlah node dan edge, density, sparsity, missing value, duplikasi, konsistensi node-edge, serta validitas atribut passing. Visualisasi topologi menunjukkan arah passing dan jumlah successful pass pada setiap relasi yang ditampilkan. Ukuran node menggambarkan PageRank, sedangkan koordinat pemain berasal dari rata-rata lokasi event passing, bukan data tracking posisi secara real-time.

Notebook juga merekap jumlah kandidat **kelas 0 dan kelas 1** pada setiap graf dan split, beserta nama pemain pengirim dan penerima. Rekap ini dibuat setelah pemisahan 70% edge konteks, sehingga kelas 1 menunjukkan edge positif yang disembunyikan sebagai target.

### 5.6 Pembagian data

Pembagian dilakukan berdasarkan pertandingan agar graf dari pertandingan yang sama tidak tersebar ke split berbeda.

| Split | Pertandingan | Jumlah graf |
|---|---|---:|
| Training | 4 perempat final dan 2 semifinal | 12 |
| Validation | Perebutan tempat ketiga | 2 |
| Testing | Final | 2 |

Data training digunakan untuk melatih model. Validation digunakan untuk memilih model terbaik dan threshold. Testing digunakan untuk evaluasi akhir.

### 5.7 Persiapan link prediction

Pada setiap graf, 70% pasangan edge positif dijadikan `message_edge_index` atau informasi hubungan yang dapat dipelajari model. Sebanyak 30% edge positif disembunyikan sebagai target.

Kandidat prediksi terdiri dari seluruh pasangan pemain berarah tanpa self-loop yang bukan bagian dari edge konteks. Setiap kandidat diberi label:

- **Kelas 0:** tidak ditemukan successful pass pada pasangan tersebut di graf lengkap.
- **Kelas 1:** terdapat minimal satu successful pass pada graf lengkap, tetapi edge tersebut disembunyikan dari input model.

Kelas 0 menggunakan asumsi *closed-world*: tidak adanya successful pass pada catatan pertandingan diperlakukan sebagai tidak adanya edge pada eksperimen. Ini bukan berarti kedua pemain secara mutlak tidak mungkin saling mengumpan.

`message_edge_index` dan `candidate_edge_index` dipisahkan agar target yang akan diprediksi tidak ikut diberikan sebagai informasi awal kepada model.

### 5.8 Pembuatan fitur pemain

Fitur model terdiri dari satu fitur kategorikal dan lima fitur numerik.

Fitur kategorikal:
- `position_code`: kategori posisi pemain yang diproses menggunakan embedding.

Fitur numerik:
- `log_outgoing`: log jumlah passing keluar dari pemain.
- `log_incoming`: log jumlah passing masuk ke pemain.
- `avg_x_context_norm`: rata-rata koordinat X yang dinormalisasi.
- `avg_y_context_norm`: rata-rata koordinat Y yang dinormalisasi.
- `has_context_location`: penanda ketersediaan informasi lokasi.

Fitur numerik dihitung hanya dari edge konteks. `StandardScaler` dipelajari dari data training, kemudian digunakan untuk mentransformasi data validation dan testing.

### 5.9 Audit kebocoran data

Fungsi `audit_sample()` memeriksa agar edge konteks tidak tumpang tindih dengan pasangan kandidat. Audit juga memastikan label kandidat sesuai dengan graf lengkap dan fitur numerik hanya berasal dari edge konteks. Hasil pemeriksaan disimpan pada `audit_df`.

### 5.10 Pembangunan dan training Directed GraphSAGE

Model `DirectedGraphSAGE` menggunakan dua layer GraphSAGE dengan *mean aggregation*. Informasi hubungan masuk dan keluar diproses secara terpisah untuk mempertahankan arah passing.

Model menggabungkan embedding posisi dan fitur numerik untuk membentuk representasi setiap pemain (`z`). Decoder kemudian menggabungkan representasi pemain pengirim dan penerima untuk menghasilkan skor hubungan berarah.

Konfigurasi utama:
- Hidden dimension: 64.
- Position embedding: 8 dimensi.
- Decoder hidden dimension: 32.
- Dropout: 0,20.
- Optimizer: Adam dengan learning rate 0,001.
- Maksimum 200 epoch dan patience 20.
- Loss: `BCEWithLogitsLoss` dengan bobot kelas positif.

Model terbaik dipilih berdasarkan Average Precision pada validation. Early stopping digunakan ketika performa validation tidak membaik sesuai batas patience.

### 5.11 Penentuan threshold dan evaluasi

Threshold dipilih dari data validation dengan mencari nilai yang menghasilkan F1-score terbaik pada kurva Precision-Recall. Threshold tersebut kemudian digunakan untuk mengubah probabilitas prediksi pada data test menjadi kelas 0 atau 1.

Evaluasi test meliputi Accuracy, Precision, Recall, F1-score, ROC-AUC, Average Precision, dan confusion matrix. Hasil prediksi juga mencantumkan kelas aktual, keputusan YA/TIDAK, dan apakah prediksi sesuai dengan label aktual.

### 5.12 Visualisasi hasil prediksi dan baseline

Visualisasi hasil prediksi menggunakan dua graf pada pertandingan final sebagai data test. Seluruh pasangan kandidat pada masing-masing graf ditampilkan. Garis hijau-toska menunjukkan prediksi **YA** atau kelas 1, sedangkan garis merah putus-putus menunjukkan prediksi **TIDAK** atau kelas 0. Nomor pemain pada lapangan merujuk pada daftar nama di panel samping.

Sebagai pembanding, notebook menggunakan Logistic Regression dengan fitur one-hot posisi pemain pengirim dan penerima. Hasil GraphSAGE dan baseline dibandingkan menggunakan ROC-AUC dan Average Precision pada validation dan testing.

## 5. Interpretasi Hasil

Probabilitas yang lebih tinggi menunjukkan bahwa model memperkirakan pasangan pemain memiliki hubungan passing berhasil. Setelah dibandingkan dengan threshold dari validation, model memberikan keputusan YA atau TIDAK.

Hasil ini menunjukkan kemampuan model dalam mengenali atau merekonstruksi hubungan passing yang disembunyikan berdasarkan sebagian jaringan yang tersedia. Hasil tersebut tidak menunjukkan siapa pemain yang akan menerima bola pada urutan waktu berikutnya dan tidak memprediksi jumlah passing atau bobot edge.

Hasil test perlu ditafsirkan secara hati-hati karena data testing hanya berasal dari satu pertandingan, yaitu final. Pemisahan dilakukan berdasarkan pertandingan, tetapi identitas tim dapat muncul pada split yang berbeda. Oleh karena itu, hasil tidak dapat langsung dianggap membuktikan kemampuan generalisasi terhadap tim yang sepenuhnya baru.

## 6. File Hasil

Seluruh hasil disimpan pada folder `PROYEK_GNN_PASSING_NETWORK_REVISI/hasil`, kecuali file model yang disimpan di folder `model`.

| File | Isi |
|---|---|
| `event_passing.csv` | Data event passing hasil ekstraksi. |
| `passing_graphs.pkl` | Objek graf passing network. |
| `graph_summary.csv` | Ringkasan setiap graf. |
| `node_features_descriptive.csv` | Informasi deskriptif node. |
| `edge_features_descriptive.csv` | Informasi deskriptif edge. |
| `ena_density_sparsity.csv` | Density dan sparsity graf. |
| `ena_graph_quality_checks.csv` | Hasil pemeriksaan kualitas graf. |
| `ena_class_0_1_summary.csv` | Jumlah kandidat kelas 0 dan 1. |
| `ena_class_0_1_player_pairs.csv` | Nama dan ID pasangan pemain pada kelas 0 dan 1. |
| `training_history.csv` | Riwayat training dan validation. |
| `test_link_predictions.csv` | Label aktual, probabilitas, dan keputusan prediksi test. |
| `test_metrics.csv` | Metrik evaluasi data test. |
| `model_baseline_comparison.csv` | Perbandingan GraphSAGE dan Logistic Regression. |
| `experiment_summary.json` | Ringkasan konfigurasi dan hasil eksperimen. |
| `TOPOLOGI_PASSING_NETWORK_*.png` | Visualisasi topologi passing network. |
| `LINK_PREDICTION_RESULTS_*.png` | Visualisasi seluruh hasil prediksi pada data test. |
| `directed_graphsage_link_prediction.pt` | Bobot model terbaik dan parameter scaler. |

## 7. Referensi

- Bayar, E. [StatsBomb Football Event Data](https://www.kaggle.com/datasets/ekrembayar/statsbomb-football-event-data). Kaggle.
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216). NeurIPS.
- Zhu, J., et al. (2024). [Pitfalls in Link Prediction with Graph Neural Networks: Understanding the Impact of Target-link Inclusion & Better Practices](https://doi.org/10.1145/3616855.3635786). WSDM.
- Li, J., et al. (2023). [Evaluating Graph Neural Networks for Link Prediction: Current Pitfalls and New Benchmarking](https://doi.org/10.52202/075280-0169). NeurIPS Datasets and Benchmarks.
- PyTorch Geometric. [Dataset Splitting](https://pytorch-geometric.readthedocs.io/en/stable/tutorial/dataset_splitting.html).
