from django.urls import path
from . import views

urlpatterns = [
    # Pages
    path('dashboard/', views.dashboard, name='dashboard'),
    path('signs/', views.my_signs, name='my_signs'),
    path('signs/add/', views.add_sign, name='add_sign'),
    path('signs/<int:sign_id>/record/', views.record_sign, name='record_sign'),
    path('signs/<int:sign_id>/delete/', views.delete_sign, name='delete_sign'),
    path('train/', views.train_model_page, name='train_model'),
    path('recognize/', views.recognize_page, name='recognize'),

    # APIs
    path('api/signs/<int:sign_id>/save-sample/', views.api_save_sample, name='api_save_sample'),
    path('api/signs/<int:sign_id>/clear-samples/', views.api_clear_samples, name='api_clear_samples'),
    path('api/train/', views.api_train_model, name='api_train'),
    path('api/predict/', views.api_predict, name='api_predict'),
    path('api/stats/', views.api_stats, name='api_stats'),
]
