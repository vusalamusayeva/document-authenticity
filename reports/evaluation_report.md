# Tam Qiymətləndirmə və Sınaq Hesabatı (#6–#9, #4, #12)

- Rejim: **synthetic_evaluation_suite_NOT_REAL_EVAL** (`data/raw` real fayl sayı: **0**)
- Staging paralel sınaq (24 doc+video sorğu, 4 worker): `p95=3.07 ms`, `avg=1.86 ms`, növbə gözləməsi=`1.13 ms`, xəta=`0/24`, pik yaddaş=`3.19 MB`, rollback=`True`

## #6 — Mənbə Cədvəli və Sızmasız Bölgü

| Mənbə | Lisenziya | Aktiv | Fayl sayı | Video | Qeyd |
| --- | --- | --- | --- | --- | --- |
| midv2020 | academic-use-only | True | 0 | 0 | Mock sənədlər, forged versiyalar yoxdur — sintetik generasiya tələb olunur |
| sidtd | check-before-use | True | 0 | 0 | Real fayl yoxdur (sınaq artefaktı istifadə olunur) |
| fakeidet2_db | request-required | True | 0 | 0 | Real fayl yoxdur (sınaq artefaktı istifadə olunur) |
| cmid | check-before-use | True | 0 | 0 | Real fayl yoxdur (sınaq artefaktı istifadə olunur) |
| doc_tamper | check-before-use | True | 0 | 0 | Real fayl yoxdur (sınaq artefaktı istifadə olunur) |
| casia_v2 | check-before-use | True | 0 | 0 | Real fayl yoxdur (sınaq artefaktı istifadə olunur) |
| cedar_signatures | check-before-use | True | 0 | 0 | Real fayl yoxdur (sınaq artefaktı istifadə olunur) |
| production_data | unknown | False | 0 | 0 | Yalnız razılıq alınmış, anonimləşdirilmiş data. Hüquq komandası ilə əlaqə tələb olunur. |

- Sızmasız (`group_id`) bölgü: `train=5`, `val=1`, `test=1` qrup

## #7 — Sənəd Təsnifatçısı və `unknown` Sinfi

| Sinif | Precision | Recall | TP | FP | FN |
| --- | --- | --- | --- | --- | --- |
| passport | 1.0 | 1.0 | 2 | 0 | 0 |
| invoice | 1.0 | 1.0 | 2 | 0 | 0 |
| certificate | 1.0 | 1.0 | 2 | 0 | 0 |
| unknown | 1.0 | 1.0 | 1 | 0 | 0 |

## #8 — Deepfake Video Analizi

- Hədlər: `manipulated_prob=0.65`, `min_face_frames=3` | Yanlış həyəcan (FP)=`0`, Buraxılmış saxtakarlıq (FN)=`0`, Nəticəsiz (`inconclusive`)=`1`

| Video ID | Əsl hal | Skor | Üz kadrları | Qərar |
| --- | --- | --- | --- | --- |
| vid_real_1 | real | 0.14 | 12 | real |
| vid_fake_1 | fake | 0.88 | 12 | fake |
| vid_noface_1 | no_face | 0.42 | 0 | inconclusive |

## #9 — İmza, Möhür və Dəyişdirilən Sahələr

| Sənəd | Tapılan sahələr | Buraxılan sahələr | İmza tapıldı | Etalon uyğunluğu | Dəyişiklik aşkarlandı |
| --- | --- | --- | --- | --- | --- |
| doc_sig_stamp_01 | amount_field, signature_box, stamp_circle | - | True | True | True |
| doc_sig_stamp_02 | signature_box, stamp_circle | date_field | True | False | False |

## #4 — AZ/EN və Çoxsəhifəli OCR Nəticələri

- Orta CER: **0.0**

| Sənəd / Səhifə | Dil | CER | AZ simvol xətası | Tarix xətası | Nömrə xətası |
| --- | --- | --- | --- | --- | --- |
| az_scan_p1 (s.1) | az | 0.0 | 0 | 0 | 0 |
| en_doc_p1 (s.1) | en | 0.0 | 0 | 0 | 0 |
| multipage_report_p1 (s.1) | az+en | 0.0 | 0 | 0 | 0 |
| multipage_report_p2 (s.2) | az+en | 0.0 | 0 | 0 | 0 |