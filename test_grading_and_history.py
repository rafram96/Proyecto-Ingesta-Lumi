import requests
import json

BASE_URL = "http://localhost:7001/grupo3-rag/evaluations"

def test_submit_evaluation():
    print("Testing Submit Evaluation...")
    payload = {
      "estudiante_id": 120,
      "respuestas": [
        {
          "pregunta_id": 10,
          "respuesta": "B) Jordi Sierra i Fabra"
        },
        {
          "pregunta_id": 11,
          "respuesta": "Lima, Perú"
        },
        {
          "pregunta_id": 12,
          "respuesta": "C) 'Loqueleo' es un sello editorial que pertenece a Santillana S. A."
        },
        {
          "pregunta_id": 13,
          "respuesta": "Podemos inferir que la obra fue creada originalmente en 2006, tuvo una edición posterior en 2013, y la edición específica para Perú es de 2016."
        },
        {
          "pregunta_id": 14,
          "respuesta": "Es importante para la transparencia y la identificación clara de la entidad legal responsable, permitiendo contactar a la editorial y asegurando el cumplimiento de derechos de autor."
        }
      ]
    }
    
    try:
        response = requests.post(f"{BASE_URL}/submit", json=payload)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print("Response:", json.dumps(data, indent=2))
            print(f"Total Score: {data.get('score_total')}")
        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Request failed: {e}")

def test_student_history():
    print("\nTesting Student History...")
    estudiante_id = 120
    try:
        response = requests.get(f"{BASE_URL}/history/student/{estudiante_id}")
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print("History:", json.dumps(data, indent=2))
        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test_submit_evaluation()
    test_student_history()
