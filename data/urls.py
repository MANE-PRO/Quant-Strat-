from django.urls import path

from . import views

urlpatterns = [
    # path("postback/", views.postback_handler, name="postback"),
    path("redirect/success/", views.redirect_success, name="redirect_success"),
    path("login", views.login, name="login"),
]
