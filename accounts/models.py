from django.db import models
from django.contrib.auth.models import User


class UserProfile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    avatar_color = models.CharField(max_length=7, default='#00f5d4')
    created_at = models.DateTimeField(auto_now_add=True)
    total_signs_trained = models.IntegerField(default=0)
    model_trained = models.BooleanField(default=False)
    last_trained = models.DateTimeField(null=True, blank=True)

    def __str__(self):
        return f"{self.user.username}'s Profile"

    class Meta:
        verbose_name = "User Profile"
