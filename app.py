# app.py
from flask import Flask, render_template, request, jsonify
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from conversation.query_processor import NewsBotQueryProcessor

app = Flask(__name__)

# Initialize processor engine
processor = NewsBotQueryProcessor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
        
    result = processor.process_query(text)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5000)