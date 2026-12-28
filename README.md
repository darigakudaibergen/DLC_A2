# DLC Assignment 2: Operation Night Shift

## Datasets (not included)
- PhiUSIIL_Phishing_URL_Dataset.csv (UCI id 967): put it in Google Drive, folder DLC_A2.
- Loghub HDFS_v1 (Zenodo record 8196385): downloaded by part2_logs.ipynb.

## Run order (Google Colab, Run all)
1. part1_phishing.ipynb (the 10 red-team URLs are inside)
2. part2_logs.ipynb
3. part3_handover.ipynb

## Prediction tool
    pip install -r requirements.txt
    python predict.py input.csv output.csv     # column url or events
    python predict.py --url 'http://made-up.example/login'

Seed: 42. URLs are treated as text only and are never opened.
