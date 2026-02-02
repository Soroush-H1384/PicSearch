import psycopg2
from pgvector.psycopg2 import register_vector

class Database():
    def __init__(self,dbname,user,password):
        self._user = user
        self._dbname = dbname
        self._password = password

    def getConnection(self):
        connection = psycopg2.connect(
            dbname = self._dbname,
            user = self._user,
            password = self._password,
            host = "localhost",
            port = 5432
        )
        return connection

    def insert(self,name,url,vector):
        try:
            connection = self.getConnection()
            cursor = connection.cursor()
            query = "INSERT INTO images (name,url,vector) VALUES(%s,%s,%s) RETURNING id"
            cursor.execute(query,(name,url,vector))
            connection.commit()
            print("insert correctly!")

        except Exception as e:
            print(f"Error: {e}")
            connection.rollback()

        finally:
            cursor.close()
            connection.close()

    def select(self,id):
        try:
            connection = self.getConnection()
            cursor = connection.cursor()
            query = "SELECT name,url FROM images WHERE id=%s"
            cursor.execute(query,(id,))
            result = cursor.fetchone()
            return result

        except Exception as e:
            print(f"Error: {e}")
            connection.rollback()
            return None

        finally:
            cursor.close()
            connection.close()

    def delete(self,vector):
        try:
            connection = self.getConnection()
            cursor = connection.cursor()
            query = "DELETE FROM imgNet WHERE vector = %s"
            cursor.execute(query,(vector,))
            connection.commit()

        except Exception as e:
            print(f"Error: {e}")
            connection.rollback()

        finally:
            connection.close()
            cursor.close()

    def getUrl(self,id):
        try:
            connection = self.getConnection()
            cursor = connection.cursor()
            query = "SELECT url FROM images WHERE id= %s"
            cursor.execute(query,(id,))
            result = cursor.fetchone()
            if result:
                return result[0]
            return None
        except Exception as e:
            print(e)
            connection.rollback
        finally:
            cursor.close()
            connection.close()
    
    def getVector(self,id):
        try:
            connection = self.getConnection()
            cursor = connection.cursor()
            query = "SELECT vector FROM images WHERE id= %s"
            cursor.execute(query,(id,))
            result = cursor.fetchone()
            if result:
                return result[0]
            return None
        except Exception as e:
            print(e)
            connection.rollback
        finally:
            cursor.close()
            connection.close()
    
    def getAll(self):
        try:
            connection = self.getConnection()
            cursor = connection.cursor()
            query = "SELECT id,name,url,vector FROM images"
            cursor.execute(query)
            result = cursor.fetchall()
            return result
        except Exception as e:
            print(e)
            connection.rollback()
        finally:
            cursor.close()
            connection.close()




# def update(id_name,new_id_name,new_vector):
#     try:
#         connection = getConnection()
#         cursor = connection.cursor()
#         if new_vector is not None:
#             query = "UPDATE imgNet SET id_name = %s, vector = %s, WHERE id_name = %s"
#             cursor.execute(query,(new_id_name,new_vector,id_name))
#         else:
#             query = "UPDATE imgNet SET"
#         query = "UPDATE"