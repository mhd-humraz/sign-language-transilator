"""
SignSpeak AI - Translator Views
Handles: dashboard, sign CRUD, model training, real-time prediction API
"""
import json
import threading
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.contrib import messages
from django.utils import timezone

# pyrefly: ignore [missing-import]
from .models import SignLabel, LandmarkSample, UserModel, PredictionLog
# pyrefly: ignore [missing-import]
from .ai_pipeline import (
    extract_features_from_landmarks,
    train_user_model,
    predict_sign,
    get_malayalam_translation,
    invalidate_model_cache,
)
from accounts.models import UserProfile


# ─────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────

@login_required
def dashboard(request):
    user = request.user
    profile, _ = UserProfile.objects.get_or_create(user=user)
    signs = SignLabel.objects.filter(user=user).order_by('-updated_at')
    ml_model = UserModel.objects.filter(user=user).first()
    recent_predictions = PredictionLog.objects.filter(user=user)[:10]
    total_samples = LandmarkSample.objects.filter(user=user).count()

    context = {
        'profile': profile,
        'signs': signs,
        'ml_model': ml_model,
        'recent_predictions': recent_predictions,
        'total_samples': total_samples,
        'sign_count': signs.count(),
    }
    return render(request, 'translator/dashboard.html', context)


# ─────────────────────────────────────────────
# Sign Management
# ─────────────────────────────────────────────

@login_required
def add_sign(request):
    """Page to record a new sign."""

    quick_labels = [
        "hello",
        "thank_you",
        "yes",
        "no",
        "help",
        "please",
        "sorry",
        "good",
        "water",
        "stop"
    ]

    if request.method == 'POST':
        label = request.POST.get('label', '').strip().lower().replace(' ', '_')
        display_name = request.POST.get('display_name', '').strip()
        malayalam = request.POST.get('malayalam', '').strip()
        description = request.POST.get('description', '').strip()

        if not label or not display_name:
            messages.error(request, 'Label and display name are required.')
            return redirect('add_sign')

        sign, created = SignLabel.objects.get_or_create(
            user=request.user,
            label=label,
            defaults={
                'display_name': display_name,
                'malayalam_translation': malayalam,
                'description': description,
            }
        )

        if not created:
            sign.display_name = display_name
            sign.malayalam_translation = malayalam
            sign.description = description
            sign.save()

        return redirect('record_sign', sign_id=sign.id)

    return render(request, 'translator/add_sign.html', {
        'quick_labels': quick_labels
    })

@login_required
def record_sign(request, sign_id):
    """Webcam recording page for a sign."""
    sign = get_object_or_404(SignLabel, id=sign_id, user=request.user)
    sample_count = sign.samples.count()
    return render(request, 'translator/record_sign.html', {
        'sign': sign,
        'sample_count': sample_count,
        'target_samples': 30,
    })


@login_required
def delete_sign(request, sign_id):
    sign = get_object_or_404(SignLabel, id=sign_id, user=request.user)
    if request.method == 'POST':
        label_name = sign.label
        sign.delete()
        # Invalidate model cache
        invalidate_model_cache(request.user.id)
        messages.success(request, f'Sign "{label_name}" deleted.')
    return redirect('dashboard')


@login_required
def my_signs(request):
    signs = SignLabel.objects.filter(user=request.user).order_by('-updated_at')
    return render(request, 'translator/my_signs.html', {'signs': signs})


# ─────────────────────────────────────────────
# API: Save Landmark Sample
# ─────────────────────────────────────────────

@login_required
@require_http_methods(["POST"])
def api_save_sample(request, sign_id):
    """
    API endpoint to save a single landmark frame.
    Body: { landmarks: [{x, y, z}, ...×21] }
    """
    sign = get_object_or_404(SignLabel, id=sign_id, user=request.user)

    try:
        data = json.loads(request.body)
        landmarks = data.get('landmarks', [])

        if len(landmarks) < 21:
            return JsonResponse({'error': 'Expected 21 landmarks'}, status=400)

        features = extract_features_from_landmarks(landmarks)
        if features is None:
            return JsonResponse({'error': 'Feature extraction failed'}, status=400)

        frame_index = sign.samples.count()
        sample = LandmarkSample(
            sign_label=sign,
            user=request.user,
            frame_index=frame_index,
        )
        sample.set_landmarks(landmarks)
        sample.set_features(features)
        sample.save()

        # Update sample count on label
        sign.sample_count = sign.samples.count()
        sign.save(update_fields=['sample_count'])

        return JsonResponse({
            'success': True,
            'sample_id': sample.id,
            'total_samples': sign.sample_count,
            'frame_index': frame_index,
        })

    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@login_required
@require_http_methods(["POST"])
def api_clear_samples(request, sign_id):
    """Clear all samples for a sign (to re-record)."""
    sign = get_object_or_404(SignLabel, id=sign_id, user=request.user)
    deleted = sign.samples.all().delete()
    sign.sample_count = 0
    sign.save(update_fields=['sample_count'])
    invalidate_model_cache(request.user.id)
    return JsonResponse({'success': True, 'deleted': deleted[0]})


# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────

@login_required
def train_model_page(request):
    """Page to trigger model training."""
    ml_model = UserModel.objects.filter(user=request.user).first()
    signs = SignLabel.objects.filter(user=request.user)
    total_samples = LandmarkSample.objects.filter(user=request.user).count()

    context = {
        'ml_model': ml_model,
        'signs': signs,
        'total_samples': total_samples,
        'sign_count': signs.count(),
    }
    return render(request, 'translator/train_model.html', context)


@login_required
@require_http_methods(["POST"])
def api_train_model(request):
    """
    API to start model training (runs synchronously for simplicity;
    can be moved to Celery for production).
    """
    try:
        data = json.loads(request.body) if request.body else {}
    except json.JSONDecodeError:
        data = {}

    model_type = data.get('model_type', 'rf')
    if model_type not in ['knn', 'rf', 'svm']:
        model_type = 'rf'

    # Update or create model record
    ml_model, _ = UserModel.objects.get_or_create(user=request.user)
    ml_model.status = 'training'
    ml_model.model_type = model_type
    ml_model.save()

    # Train
    result = train_user_model(request.user, model_type=model_type)

    if result['status'] == 'ready':
        ml_model.status = 'ready'
        ml_model.accuracy = result['accuracy']
        ml_model.model_file_path = result['model_path']
        ml_model.label_encoder_path = result['encoder_path']
        ml_model.total_samples = result['total_samples']
        ml_model.total_classes = result['total_classes']
        ml_model.training_log = result['message']
        ml_model.save()

        # Update profile
        profile, _ = UserProfile.objects.get_or_create(user=request.user)
        profile.model_trained = True
        profile.last_trained = timezone.now()
        profile.save()

        invalidate_model_cache(request.user.id)

        return JsonResponse({
            'success': True,
            'accuracy': result['accuracy'],
            'total_samples': result['total_samples'],
            'total_classes': result['total_classes'],
            'message': result['message'],
        })
    else:
        ml_model.status = 'failed'
        ml_model.training_log = result['message']
        ml_model.save()
        return JsonResponse({'success': False, 'message': result['message']}, status=400)


# ─────────────────────────────────────────────
# Real-Time Prediction
# ─────────────────────────────────────────────

@login_required
def recognize_page(request):
    """Real-time sign recognition page."""
    ml_model = UserModel.objects.filter(user=request.user).first()
    signs = SignLabel.objects.filter(user=request.user)
    return render(request, 'translator/recognize.html', {
        'ml_model': ml_model,
        'signs': signs,
    })


@login_required
@require_http_methods(["POST"])
def api_predict(request):
    """
    API endpoint for real-time prediction.
    Body: { landmarks: [{x, y, z}, ...×21] }
    """
    try:
        data = json.loads(request.body)
        landmarks = data.get('landmarks', [])

        if not landmarks:
            return JsonResponse({'error': 'No landmarks provided'}, status=400)

        result = predict_sign(request.user, landmarks)

        if 'error' in result:
            return JsonResponse({'error': result['error']}, status=400)

        predicted_label = result['predicted_label']
        confidence = result['confidence']

        # Get Malayalam translation
        sign_label_obj = SignLabel.objects.filter(
            user=request.user, label=predicted_label
        ).first()

        if sign_label_obj and sign_label_obj.malayalam_translation:
            malayalam = sign_label_obj.malayalam_translation
            display_name = sign_label_obj.display_name
        else:
            malayalam = get_malayalam_translation(predicted_label)
            display_name = predicted_label.replace('_', ' ').title()

        # Log prediction (throttled — only if confidence > 0.6)
        if confidence > 0.6:
            PredictionLog.objects.create(
                user=request.user,
                predicted_label=predicted_label,
                confidence=confidence,
                malayalam_output=malayalam,
            )

        return JsonResponse({
            'predicted_label': predicted_label,
            'display_name': display_name,
            'confidence': confidence,
            'malayalam': malayalam,
        })

    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


# ─────────────────────────────────────────────
# Stats API
# ─────────────────────────────────────────────

@login_required
def api_stats(request):
    user = request.user
    signs = SignLabel.objects.filter(user=user)
    total_samples = LandmarkSample.objects.filter(user=user).count()
    ml_model = UserModel.objects.filter(user=user).first()

    sign_data = [
        {
            'label': s.label,
            'display_name': s.display_name,
            'sample_count': s.sample_count,
            'malayalam': s.malayalam_translation,
        }
        for s in signs
    ]

    return JsonResponse({
        'sign_count': signs.count(),
        'total_samples': total_samples,
        'model_status': ml_model.status if ml_model else 'none',
        'model_accuracy': ml_model.accuracy if ml_model else None,
        'signs': sign_data,
    })
