# Content-Based Image Retrieval (CBIR) System
**Using ResNet18, Brute-Force kNN, LSH, and Annoy**

##  Overview
This project implements a **Content-Based Image Retrieval (CBIR)** system that retrieves visually similar images based on their content rather than textual metadata.

Images are converted into **512-dimensional embedding vectors** using a pre-trained **ResNet18** model. These embeddings are stored in a custom vector database and queried using different similarity search algorithms.

The system supports:
- **Exact search** using Brute-Force kNN
- **Approximate search** using Locality Sensitive Hashing (LSH)
- **Approximate search** using Annoy Trees
- A **Tkinter-based GUI** for interactive image search and visualization

---

##  Features
- Image embedding using **ResNet18**
- Vector database with persistent storage (PostgreSQL + pgvector)
- CRUD support for vector storage
- Multiple similarity search algorithms:
    - Brute-Force kNN (Exact)
    - Locality Sensitive Hashing (LSH)
    - Annoy (Random Projection Trees)
- Interactive **Tkinter GUI**
- Similarity visualization using **Matplotlib**
- Custom image dataset support

---

## 🧠 System Architecture

### Input Image
### ↓
### ResNet18 Embedding (512D)
### ↓
### Vector Database (PostgreSQL)
### ↓
### Similarity Search Engine
### ↓
### Top-K Similar Images (GUI)


---

## 📂 Project Structure

### ├── GUI.py  Tkinter graphical user interface
### ├── DSP.py  Embedding, kNN, LSH, Annoy implementations
### ├── database.py  PostgreSQL vector database operations
### ├── config.txt  Database configuration file
### └── README.md

---

## 🛠️ Requirements
Make sure you have Python **3.8+** installed.

### Python Libraries
```bash
pip install torch torchvision pillow numpy matplotlib annoy psycopg2 pgvector
```
---
## Database:
- **PostgreSQL**
- **pgvector extension enabled**
---
## ⚙️ Database Setup
* config.txt
* Create a file named config.txt in the project root directory with the following format :
## `dbname|username|password`
* Example:
## `BOB|postgres|1234`
## Database Table Schema:
 ````
CREATE TABLE images (
id INTEGER PRIMARY KEY,
name TEXT,
url TEXT,
vector VECTOR(512),
hashed TEXT
); 
````
---
# ▶️ How to Run:
## 1️⃣ Start the GUI
```bash
python GUI.py
```
##  ️2️⃣ Using the Application
1. Upload a query image
2. Choose a search algorithm
   * LSH (Fast)
   * Brute Force (Exact)
   * Annoy Tree 
3. Select the number of top-K results
4. Click START SEARCH
5. View similar images and similarity charts 

---

# 🔍 Implemented Algorithms:
## 🔹 Brute-Force kNN 
* Computes cosine similarity between query vector and all database vectors
* Time Complexity: O(N × D)
* Highest accuracy, slowest performance
## 🔹 Locality Sensitive Hashing (LSH) 
* Uses random projections to hash vectors into buckets
* Multiple hash tables used to improve recall
* Sub-linear query time in practice
* Fast but approximate
## 🔹 Annoy (Random Projection Trees)
* Tree-based approximate nearest neighbor search
* Uses angular distance
* Efficient for large datasets
---
# 📊 Visualization
* Displays retrieved images with similarity scores
* Scatter plot and bar chart for similarity analysis
* Embedded directly inside the GUI using Matplotlib
---
# 🖼️ GUI Screenshot

* The GUI allows image upload, algorithm selection, result visualization, and similarity analysis in a single interface.

![img.png](img.png)


---
# 📈 Performance Notes

* Brute-force provides exact results but scales poorly
* LSH significantly reduces search time with minimal accuracy loss
* Annoy offers a good balance between speed and precision
---
# 🧪 Dataset
* Custom image dataset created by the authors
* Image paths are stored directly in the database
* Embeddings generated once and reused