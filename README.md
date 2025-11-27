# steprecipe
code for step recipe project

# Install dependencies
pip install -r requirements.txt

# Train with default settings
python train.py --batch_size 8 --num_epochs 50 --device cuda

# Run inference
python inference.py --checkpoint checkpoints/best_model.pt --top_k 5
