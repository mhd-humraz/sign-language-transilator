from django.contrib import admin
from .models import SignLabel, LandmarkSample, UserModel, PredictionLog


@admin.register(SignLabel)
class SignLabelAdmin(admin.ModelAdmin):
    list_display = ['user', 'label', 'display_name', 'sample_count', 'created_at']
    list_filter = ['user']
    search_fields = ['label', 'display_name', 'user__username']


@admin.register(LandmarkSample)
class LandmarkSampleAdmin(admin.ModelAdmin):
    list_display = ['user', 'sign_label', 'frame_index', 'created_at']
    list_filter = ['user', 'sign_label']


@admin.register(UserModel)
class UserModelAdmin(admin.ModelAdmin):
    list_display = ['user', 'model_type', 'status', 'accuracy', 'total_samples', 'updated_at']
    list_filter = ['status', 'model_type']


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = ['user', 'predicted_label', 'confidence', 'malayalam_output', 'created_at']
    list_filter = ['user']
