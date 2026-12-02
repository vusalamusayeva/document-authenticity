# Qiymətləndirmə və Sınaq Hesabatı (#6–#9, #4, #12)

- Tapılan real faylların sayı (`data/raw`): **0**
- Staging paralel sınaq (20 sorğu, 4 worker): `p95=3.63 ms`, `avg=2.08 ms`, xəta=`0/20`, pik yaddaş=`0.42 MB`, rollback=`True`

## #6 — Mənbə Cədvəli və Çatışmayan Məlumatlar

| Mənbə | Lisenziya | Aktiv | Fayl sayı | Video | Qeyd |
| --- | --- | --- | --- | --- | --- |
| midv2020 | academic-use-only | True | 0 | 0 | Mock sənədlər, forged versiyalar yoxdur — sintetik generasiya tələb olunur |
| sidtd | check-before-use | True | 0 | 0 | Real nümunələr əlavə edilməyib |
| fakeidet2_db | request-required | True | 0 | 0 | Real nümunələr əlavə edilməyib |
| cmid | check-before-use | True | 0 | 0 | Real nümunələr əlavə edilməyib |
| doc_tamper | check-before-use | True | 0 | 0 | Real nümunələr əlavə edilməyib |
| casia_v2 | check-before-use | True | 0 | 0 | Real nümunələr əlavə edilməyib |
| cedar_signatures | check-before-use | True | 0 | 0 | Real nümunələr əlavə edilməyib |
| production_data | unknown | False | 0 | 0 | Yalnız razılıq alınmış, anonimləşdirilmiş data. Hüquq komandası ilə əlaqə tələb olunur. |

## Digər Bəndlərin Hazırkı Statusu

- **#7 (Sənəd təsnifatçısı):** Real sinif nümunələri və `unknown` sənədlər daxil edilməyib.
- **#8 (Deepfake video analizi):** Orijinal, manipulyasiya edilmiş və üz görünməyən real videolar daxil edilməyib.
- **#9 (İmza, möhür və dəyişdirilən sahələr):** İşarələnmiş sənədlər və imza etalonları daxil edilməyib.
- **#4 (Konteynerdə AZ/EN OCR):** Konteyner daxilində AZ skan, EN PDF və çoxsəhifəli sənəd testi icra olunmalıdır.