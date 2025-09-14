from rest_framework import viewsets
from rest_framework.response import Response

from news.tasks import get_news


class NewsViewSet(viewsets.ModelViewSet):
    def list(self, request, *args, **kwargs):
        data = get_news()
        return Response(data)
