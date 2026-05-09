#!/bin/bash
# SignSpeak AI - Quick Setup Script

echo "╔════════════════════════════════╗"
echo "║      SignSpeak AI Setup        ║"
echo "╚════════════════════════════════╝"

# Create virtualenv
python3 -m venv venv 2>/dev/null || python -m venv venv
echo "✓ Virtual environment created"

# Activate
source venv/bin/activate 2>/dev/null || venv\Scripts\activate 2>/dev/null
echo "✓ Activated"

# Install
pip install -r requirements.txt -q
echo "✓ Dependencies installed"

# Migrations
python manage.py makemigrations accounts translator
python manage.py migrate
echo "✓ Database ready"

# Create dirs
mkdir -p media/user_data models_dir
echo "✓ Directories created"

echo ""
echo "✅ Setup complete!"
echo "   Run: python manage.py runserver"
echo "   Open: http://127.0.0.1:8000"
