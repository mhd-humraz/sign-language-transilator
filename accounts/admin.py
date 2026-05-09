from django.contrib import admin
from .models import UserProfile

@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ['user', 'total_signs_trained', 'model_trained', 'created_at']
    list_filter = ['model_trained']
