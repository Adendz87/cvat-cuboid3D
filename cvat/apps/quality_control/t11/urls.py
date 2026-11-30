"""URL routing for T11 Quality Assessment."""
from django.urls import path
from . import views

urlpatterns = [
    path("tasks/<int:pk>/evaluate", views.trigger_evaluation, name="t11-evaluate"),
    path("tasks/<int:pk>/status", views.get_evaluation_status, name="t11-status"),
    path("tasks/<int:pk>/results", views.get_evaluation_results, name="t11-results"),
]
