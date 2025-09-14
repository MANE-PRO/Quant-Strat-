import json
import os

from django.core.cache import cache
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.csrf import csrf_exempt
from dotenv import load_dotenv

from .data_fetch_utils import ZerodhaOHLCFetcher

kite = ZerodhaOHLCFetcher()


@csrf_exempt
def redirect_success(request):
    request_token = request.GET.get("request_token")
    cache.set("zerodha_request_token", request_token, timeout=60 * 60 * 12)
    if not request_token:
        return HttpResponse("No request token received.", status=400)

    try:
        data = kite.generate_session(request_token)
        access_token = data["access_token"]
        public_token = data["public_token"]
        user_profile = kite.kite.profile()
        cache.set("zerodha_access_token", access_token, timeout=60 * 60 * 12)
        print("ji")
        print(access_token)

        return HttpResponse(
            f"Access token generated and saved: {access_token}, user_profile: {user_profile}"
        )
    except Exception as e:
        return HttpResponse(f"Error: {str(e)}", status=500)


@csrf_exempt
def login(request):
    login_url = kite.kite.login_url()
    return redirect(login_url)
