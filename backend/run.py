from app import app

if __name__ == '__main__':
    print("=" * 80)
    print("🎙️  SPEECH EMOTION DETECTION API")
    print("=" * 80)
    print("\n✅ Server running on http://localhost:5000")
    print("\nAvailable endpoints:")
    print("  - GET  /api/health      - Health check")
    print("  - GET  /api/metrics     - Model metrics")
    print("  - POST /api/predict     - Predict emotion & speaker")
    print("  - GET  /api/emotions    - Get supported emotions")
    print("  - GET  /api/speakers    - Get known speakers")
    print("\n" + "=" * 80 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)