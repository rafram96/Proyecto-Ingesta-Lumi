#!/usr/bin/env python3
"""
Script para probar los endpoints del LLM
"""
import requests
import json

BASE_URL = "http://localhost:7001"  # Cambiar a la IP del servidor si es remoto

def test_llm_health():
    """Prueba el health check del LLM"""
    print("\n=== Test: LLM Health Check ===")
    try:
        response = requests.get(f"{BASE_URL}/llm/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

def test_llm_generate():
    """Prueba la generación de texto"""
    print("\n=== Test: LLM Generate ===")
    try:
        payload = {
            "prompt": "Explica qué es un sistema RAG en 2 párrafos",
            "max_tokens": 300
        }
        response = requests.post(f"{BASE_URL}/llm/generate", json=payload)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

def test_llm_chat():
    """Prueba el endpoint de chat"""
    print("\n=== Test: LLM Chat ===")
    try:
        payload = {
            "prompt": "¿Qué es LLaMA?",
            "max_tokens": 200
        }
        response = requests.post(f"{BASE_URL}/llm/chat", json=payload)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

def test_llm_spanish():
    """Prueba con un prompt en español"""
    print("\n=== Test: LLM en Español ===")
    try:
        payload = {
            "prompt": "Explica en español qué es la inteligencia artificial en 3 líneas",
            "max_tokens": 150
        }
        response = requests.post(f"{BASE_URL}/llm/chat", json=payload)
        print(f"Status: {response.status_code}")
        data = response.json()
        print(f"Pregunta: {data.get('question')}")
        print(f"Respuesta: {data.get('answer')}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("PRUEBAS DE ENDPOINTS LLM - LLaMA 3.2")
    print("=" * 60)
    
    tests = [
        ("Health Check", test_llm_health),
        ("Generate Text", test_llm_generate),
        ("Chat", test_llm_chat),
        ("Spanish Test", test_llm_spanish),
    ]
    
    results = []
    for test_name, test_func in tests:
        result = test_func()
        results.append((test_name, result))
    
    print("\n" + "=" * 60)
    print("RESULTADOS")
    print("=" * 60)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    print(f"\nTotal: {passed}/{total} tests pasaron")
