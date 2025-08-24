# BERT Transformers for NER
# Create conda env
- `conda create -n ner_env python=3.10.14 -y`
- `conda activate ner_env`

# Requirements
`pip install -r requirements.txt`

# Run
`python ner_main.py --csv './dataset/ner_dataset.csv' --model_name_or_path bert-base-cased --output_dir ./ner_model --epochs 50 --batch_size 16`

# Model deployment using FastAPI
- `cd /fastAPI-path/`
- `uvicorn ner_api:app --host 0.0.0.0 --port 8080 --reload`
