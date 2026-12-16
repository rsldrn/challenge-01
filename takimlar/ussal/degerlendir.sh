#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). İnternet bağlantısı gerektirmez.
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# src/degerlendir.py test-seti/ üzerinde Model A (makro-F1) ve Model B'yi (sanal sensör R², NRMSE)
# çalıştırır; C7x TIDL ile CPU'yu karşılaştırır ve $CIKTI_DIZINI/sonuc.json ile ayrintilar.json yazar.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/degerlendir.py \
    --test-seti "${TEST_SETI:-test-seti}" \
    --model-dizini model \
    --cikti "${CIKTI_DIZINI:-cikti}" \
    --cpu-kiyas
