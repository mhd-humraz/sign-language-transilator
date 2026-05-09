from django.db import models
from django.contrib.auth.models import User
import json
import numpy as np

def convert_numpy(obj):

    if isinstance(obj, np.float32):
        return float(obj)

    if isinstance(obj, np.float64):
        return float(obj)

    if isinstance(obj, np.int32):
        return int(obj)

    if isinstance(obj, np.int64):
        return int(obj)

    if isinstance(obj, list):
        return [convert_numpy(x) for x in obj]

    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}

    return obj

class SignLabel(models.Model):
    """Represents a sign label/meaning that a user has defined."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='sign_labels')
    label = models.CharField(max_length=100)  # e.g., "hello", "thank_you"
    display_name = models.CharField(max_length=100)  # e.g., "Hello", "Thank You"
    malayalam_translation = models.CharField(max_length=200, blank=True)
    description = models.TextField(blank=True)
    sample_count = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ['user', 'label']
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.user.username} - {self.label}"


class LandmarkSample(models.Model):
    """Stores extracted hand landmark data for a sign sample."""
    sign_label = models.ForeignKey(SignLabel, on_delete=models.CASCADE, related_name='samples')
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='samples')
    # Store 21 landmarks × 3 coords (x, y, z) = 63 floats as JSON
    landmarks_json = models.TextField()
    # Normalized flat feature vector (63 values) as JSON
    features_json = models.TextField(blank=True)
    frame_index = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    def get_landmarks(self):
        return json.loads(self.landmarks_json)
        
    def set_landmarks(self, data):
        self.landmarks_json = json.dumps(convert_numpy(data))

    def get_features(self):
        if self.features_json:
            return json.loads(self.features_json)
        return []

    def set_features(self, data):
        self.features_json = json.dumps(convert_numpy(data))

    def __str__(self):
        return f"{self.sign_label.label} - frame {self.frame_index}"

    class Meta:
        ordering = ['created_at']


class UserModel(models.Model):
    """Tracks the trained ML model for each user."""
    MODEL_TYPES = [
        ('knn', 'K-Nearest Neighbors'),
        ('rf', 'Random Forest'),
        ('svm', 'Support Vector Machine'),
    ]
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('training', 'Training'),
        ('ready', 'Ready'),
        ('failed', 'Failed'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='ml_model')
    model_type = models.CharField(max_length=20, choices=MODEL_TYPES, default='rf')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    accuracy = models.FloatField(null=True, blank=True)
    model_file_path = models.CharField(max_length=500, blank=True)
    label_encoder_path = models.CharField(max_length=500, blank=True)
    total_samples = models.IntegerField(default=0)
    total_classes = models.IntegerField(default=0)
    training_log = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.username} - {self.model_type} [{self.status}]"


class PredictionLog(models.Model):
    """Logs real-time predictions for analytics."""
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='predictions')
    predicted_label = models.CharField(max_length=100)
    confidence = models.FloatField(default=0.0)
    malayalam_output = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.user.username}: {self.predicted_label} ({self.confidence:.2f})"
