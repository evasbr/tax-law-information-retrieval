# Sumber Dataset Peraturan Perpajakan

Dataset ini berisi 150 dokumen peraturan perpajakan Indonesia dalam berkas `peraturan_pajak.csv`.
Seluruh teks diambil dari halaman detail peraturan di situs resmi Direktorat Jenderal Pajak, yaitu https://www.pajak.go.id/id/peraturan.
Pengumpulan data dilakukan pada tanggal 2 Desember 2026 dengan skrip Python yang membuka halaman peraturan satu per satu dan mengikuti tautan "Peraturan Terkait" di setiap halaman.
Setiap baris memiliki tujuh kolom: `id`, `judul`, `jenis`, `nomor`, `tahun`, `isi`, dan `sumber`.
Kolom `jenis` memuat singkatan jenis peraturan, yaitu UU (11 dokumen), PP (8), PMK (70), PER DJP (57), dan KMK (4).
Kolom `isi` dibentuk dari pokok bahasan peraturan ("Tentang ...") yang diikuti bagian "Menimbang" dari teks resmi peraturan tersebut.
Bagian "Menimbang" dipakai karena situs pajak.go.id tidak menampilkan abstrak, sedangkan bagian ini menjelaskan alasan dan pokok pengaturan dengan bahasa resmi.
Teks "Menimbang" yang lebih panjang dari 300 kata dipotong pada kata ke-300 dan diberi tanda "...".
Peraturan yang tidak berkaitan dengan pajak, misalnya tentang organisasi kantor, teknologi informasi, atau Penerimaan Negara Bukan Pajak, tidak dimasukkan ke dalam dataset.
Kolom `sumber` berisi alamat halaman tempat teks setiap dokumen diambil, sehingga setiap baris dapat diperiksa kembali.
