from django.contrib import admin
from django.urls import include, path
from rest_framework.routers import DefaultRouter

from news.backend import NewsViewSet

router = DefaultRouter()
router.register(r"", NewsViewSet, basename="news")

urlpatterns = [
    path("", include(router.urls)),
]
