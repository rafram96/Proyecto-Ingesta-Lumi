import requests
import json
import sys

# Base URL - adjust if running on a different port
BASE_URL = "http://localhost:8000/grupo3-rag/evaluations"

def test_get_submissions(eval_id):
    print(f"Testing GET /evaluations/{eval_id}/submissions...")
    try:
        response = requests.get(f"{BASE_URL}/{eval_id}/submissions")
        if response.status_code == 200:
            print("Success!")
            data = response.json()
            print(json.dumps(data, indent=2, ensure_ascii=False))
            
            if isinstance(data, list):
                print(f"Found {len(data)} submissions.")
                for sub in data:
                    print(f"  - Student: {sub.get('nombre_estudiante')} (ID: {sub.get('estudiante_id')})")
                    print(f"    Score: {sub.get('score_promedio')} - Level: {sub.get('nivel_logro')}")
            else:
                print("ERROR: Response is not a list.")
                
        elif response.status_code == 404:
            print("Evaluation not found (404).")
        else:
            print(f"Failed with status code: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        eval_id = sys.argv[1]
    else:
        print("Usage: python test_get_submissions.py <eval_id>")
        # Try to list evaluations first to get a valid ID
        print("\nListing evaluations to find a valid ID...")
        try:
            list_resp = requests.get(f"{BASE_URL}/list?limit=5")
            if list_resp.status_code == 200:
                evals = list_resp.json()
                if evals:
                    print(f"Found {len(evals)} evaluations. Testing the first one (ID: {evals[0]['evaluacion_id']})...")
                    eval_id = evals[0]['evaluacion_id']
                else:
                    print("No evaluations found. Please create one first.")
                    sys.exit(1)
            else:
                print("Failed to list evaluations.")
                sys.exit(1)
        except Exception as e:
            print(f"Error listing evaluations: {e}")
            sys.exit(1)

    test_get_submissions(eval_id)
