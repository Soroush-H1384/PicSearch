import torchvision.models as models
import torch
import torchvision.transforms as transforms
from PIL import Image
import os, ast
from database import Database
from annoy import AnnoyIndex
import numpy as np
import matplotlib.pyplot as plt

class MonkEyeBuilder:
    def __init__(self):
        self._number_vector = None
        self._number_tree = None
        self._annoy_index = None
        self._annoy_file = None
        self._model = None
        self._database = None

    def set_number_tree(self,number_tree):
        self._number_tree = number_tree
        return self
    
    def set_number_vector(self,number_vector):
        self._number_vector = number_vector
        return self
    
    def set_annoy_index(self,literal):
        if self._number_vector is None:
            raise ValueError("number_vector is not set yet")
        else:
            self._annoy_index = AnnoyIndex(self._number_vector,literal)
            return self
        
    def set_annoy_file(self,annoy_file):
        self._annoy_file = annoy_file
        return self
    
    def set_model(self):
        resnet = models.resnet18(pretrained=True)
        resnet.eval()
        self._model = resnet
        return self
    
    def set_database(self,config):
        """
        Create a Database object.
            Args:
                config (str): path to the config.txt file.
        """
        with open(config,"r") as config_file:
            dbname,user,password = config_file.read().split("|")
            self._database = Database(dbname,user,password)
            return self
        
    def build(self):
        return MonkEye(
            self._number_vector,
            self._number_tree,
            self._annoy_index,
            self._annoy_file,
            self._model,
            self._database,
        )
    
class MonkEye:
    def __init__(self,number_vector,number_tree,annoy_index,annoy_file,model,database):
        self._number_vector = number_vector
        self._number_tree = number_tree
        self._annoy_index = annoy_index
        self._annoy_file = annoy_file
        self._model = model
        self._database = database
        self._projected = None
    
    def embedder(self,imgPath):
        """
            Convert an image to 512-dimensional vector.
            Args:
                resnet: a pretrained model from resnet18.
                imgPath: image directory.
            Returns:
                feature (list): A list of 512 numbers(float).
        """
        feature_extractor = torch.nn.Sequential(*list(self._model.children())[:-1])

        transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean = [0.485,0.456,0.406],
                std=[0.229,0.224,0.225]
            )
        ])
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir,imgPath)
        img = Image.open(file_path)
        img_tensor = transform(img).unsqueeze(0) 

        with torch.no_grad():
            feature = feature_extractor(img_tensor)
            feature = feature.view(feature.size(0),-1)
            feature = feature.numpy().flatten().tolist()
            return feature
        
    
    # def view_folder(self,folder):
    #     for filename in os.listdir(folder):
    #         name = os.path.splitext(filename)[0]
    #         img_dir = os.path.join(folder,filename)
    #         vector = self.embedder(img_dir)
    #         self._database.insert(name,img_dir,vector)
    #         print(f"{filename} added!")
    #     print("folder viewd completely!!")

    def remind(self,table):
        images_information = self._database.getAll()
        for image_information in images_information:
            image_id = image_information[0]
            image_vector = ast.literal_eval(image_information[3])
            node = Node(image_id,image_vector)
            table.insert(node)
        print("complete!")

    def create_chart(self,vectors_information):
        x = np.array([id for id in vectors_information[0]])
        y = np.array([similarity for similarity in vectors_information[1]])
        fig,ax = plt.subplots()
        ax.scatter(x,y)
        ax.set_xlabel("id")
        ax.set_ylabel("similarity")
        ax.set_ylim(0,1)
        return fig
class hnsw_graph:
    def __init__():
        pass

    def insert(self,node):
        pass

    def search_image(self,vector):
        pass

class annoy_tree:
    def __init__(self,number_tree,number_vector):
        self.number_tree = number_tree
        self.tree = AnnoyIndex(number_vector, 'angular')
    
    def insert(self,node):
        self.tree.add_item(node.id,node.vector)

    def building(self):
        self.tree.build(self.number_tree)

    def search_image(self,vector,number):
        ids,distances = self.tree.get_nns_by_vector(vector,number,include_distances=True)
        results = []
        for id , distance in zip(ids,distances):
            results.append((id,1-(distance/2)))
        return results
    
class Hash_table:
    def __init__(self,number):
        self._bucket = {i:[] for i in range(number)}
        self.projections = self.create_projections(8,512)

    def _hash(self,vector):
        bits = ""
        for projection in self.projections:
            bit = np.dot(vector,projection)
            if bit > 0:
                bits += "1"
            else:
                bits += "0"
        index = int(bits,2)
        return index
    
    def insert(self,node):
        index = self._hash(node.vector)
        self._bucket[index].append(node)

    def create_projections(self,number_hash,number_vector):
        projections = np.random.randn(number_hash,number_vector)
        return projections

    def load_projection(self,path):
        self._projections = np.load(path)
        print("projection load successfully!!!")
    
    def save_projections(self,path):
        try:
            np.save(path,self._projections)
        except Exception as e:
            print(e)

    def search_image(self,vector):
        condidate = []
        index = self._hash(vector)
        for node in self._bucket[index]:
            similarity = self._comparison(vector,node.vector)
            condidate.append((node.id,similarity))
        return condidate
    
    def _comparison(self,vector1,vector2):
        vector1 = np.array(vector1)
        vector2 = np.array(vector2)
        cosine_similarity = np.dot(vector1,vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))
        return float(round(cosine_similarity,2))

class Table:
    def __init__(self):
        self._bucket = []
    
    def insert(self,node):
        self._bucket.append(node)

    def search_image(self,vector):
        condidate = []
        for node in self._bucket:
            similarity = self._comparison(vector,node.vector)
            condidate.append((node.id,similarity))
        return condidate

    def _comparison(self,vector1,vector2):
        vector1 = np.array(vector1)
        vector2 = np.array(vector2)
        cosine_similarity = np.dot(vector1,vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))
        return float(cosine_similarity)


class Node:
    def __init__(self,id,vector):
        self.id = id
        self.vector = vector
    


    

    