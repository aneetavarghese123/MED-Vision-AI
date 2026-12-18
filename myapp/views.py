import logging

from threading import RLock

from django.shortcuts import render, redirect
from django.contrib import messages
from django.http import HttpResponseNotAllowed


# Existing AI services

from .model_comparison_service import compare_uploaded_image

from .conformal_service import evaluate_all_models

from .retrieval_service import get_retrieval_service

from .corruption_image_service import generate_corruption_images

from .performance_service import get_performance_data


# Shared image and result management

from .analysis_session_service import (

    save_uploaded_image,

    remove_current_image,

    open_current_image,

    get_analysis_context,

    get_analysis_result,

    save_analysis_result,

    cleanup_expired_analyses

)


logger = logging.getLogger(__name__)

analysis_lock = RLock()


# ==========================================================
# COMMON PAGE CONTEXT
# ==========================================================

def page_context(request, active_page):

    context = get_analysis_context(request)

    context["active_page"] = active_page

    context["analysis_completed"] = False

    return context


# ==========================================================
# SHARED CLASSIFICATION RESULTS
# ==========================================================

def get_classification_results(request):

    result = get_analysis_result(
        request,
        "classification"
    )

    # Return previously calculated results

    if result is not None:

        return result

    # Run classification only when required

    with open_current_image(request) as photo:

        result = compare_uploaded_image(photo)

    save_analysis_result(
        request,
        "classification",
        result
    )

    return result


# ==========================================================
# DASHBOARD
# ==========================================================

def home(request):

    with analysis_lock:

        context = page_context(request, "home")

        try:

            data = get_performance_data()

            context["data"] = data

            context["models"] = data[
                "classification"
            ]["clean_comparison"]

            context["classification_result"] = (
                get_analysis_result(
                    request,
                    "classification"
                )
            )

        except Exception:

            logger.exception("Dashboard loading failed")

            context["error"] = (
                "Unable to load research performance data."
            )

        return render(
            request,
            "home.html",
            context
        )


# ==========================================================
# UPLOAD SHARED X-RAY
# ==========================================================

def upload_xray(request):

    if request.method != "POST":

        return HttpResponseNotAllowed(["POST"])

    photo = request.FILES.get("xray_image")

    try:

        with analysis_lock:

            cleanup_expired_analyses()

            save_uploaded_image(request, photo)

        messages.success(
            request,
            "X-ray uploaded successfully. "
            "You can now access all analysis modules."
        )

    except ValueError as e:

        messages.error(request, str(e))

    except Exception:

        logger.exception("X-ray upload failed")

        messages.error(
            request,
            "Unable to upload the X-ray image."
        )

    return redirect("home")


# ==========================================================
# REMOVE SHARED X-RAY
# ==========================================================

def remove_xray(request):

    if request.method != "POST":

        return HttpResponseNotAllowed(["POST"])

    try:

        with analysis_lock:

            remove_current_image(request)

        messages.success(
            request,
            "X-ray and previous analysis results removed."
        )

    except Exception:

        logger.exception("Image removal failed")

        messages.error(
            request,
            "Unable to remove the current image."
        )

    return redirect("home")


# ==========================================================
# CLASSIFICATION GET
# ==========================================================

def classification(request):

    with analysis_lock:

        context = page_context(
            request,
            "classification"
        )

        result = get_analysis_result(
            request,
            "classification"
        )

        if result is not None:

            context.update({

                "comparison": result,

                "models": result["models"],

                "primary_prediction":
                    result["primary_prediction"],

                "consensus": result["consensus"],

                "analysis_completed": True

            })

        return render(
            request,
            "classification.html",
            context
        )


# ==========================================================
# CLASSIFICATION POST
# ==========================================================

def classification_post(request):

    if request.method != "POST":

        return HttpResponseNotAllowed(["POST"])

    try:

        with analysis_lock:

            get_classification_results(request)

        messages.success(
            request,
            "Classification completed successfully."
        )

        return redirect("classification")

    except ValueError as e:

        messages.error(request, str(e))

    except Exception:

        logger.exception("Classification failed")

        messages.error(
            request,
            "Unable to complete classification."
        )

    return redirect("classification")


# ==========================================================
# CONFORMAL PREDICTION GET
# ==========================================================

def conformal(request):

    with analysis_lock:

        context = page_context(
            request,
            "conformal"
        )

        result = get_analysis_result(
            request,
            "conformal"
        )

        if result is not None:

            comparison = get_analysis_result(
                request,
                "classification"
            )

            context.update({

                "comparison": comparison,

                "conformal_result": result,

                "models": result["models"],

                "analysis_completed": True

            })

        return render(
            request,
            "conformal.html",
            context
        )


# ==========================================================
# CONFORMAL PREDICTION POST
# ==========================================================

def conformal_post(request):

    if request.method != "POST":

        return HttpResponseNotAllowed(["POST"])

    try:

        with analysis_lock:

            result = get_analysis_result(
                request,
                "conformal"
            )

            if result is None:

                # Reuse existing classification probabilities

                comparison = get_classification_results(
                    request
                )

                # Generate conformal prediction sets

                result = evaluate_all_models(
                    comparison
                )

                save_analysis_result(
                    request,
                    "conformal",
                    result
                )

        messages.success(
            request,
            "Conformal prediction completed successfully."
        )

        return redirect("conformal")

    except ValueError as e:

        messages.error(request, str(e))

    except Exception:

        logger.exception("Conformal prediction failed")

        messages.error(
            request,
            "Unable to generate conformal prediction sets."
        )

    return redirect("conformal")


# ==========================================================
# MEDICAL REPORT RETRIEVAL GET
# ==========================================================

def retrieve_reports(request):

    with analysis_lock:

        context = page_context(
            request,
            "retrieval"
        )

        results = get_analysis_result(
            request,
            "retrieval"
        )

        if results is not None:

            context.update({

                "results": results,

                "total_results": len(results),

                "analysis_completed": True

            })

        return render(
            request,
            "retrieval.html",
            context
        )


# ==========================================================
# MEDICAL REPORT RETRIEVAL POST
# ==========================================================

def retrieve_reports_post(request):

    if request.method != "POST":

        return HttpResponseNotAllowed(["POST"])

    try:

        with analysis_lock:

            results = get_analysis_result(
                request,
                "retrieval"
            )

            if results is None:

                with open_current_image(request) as photo:

                    service = get_retrieval_service()

                    results = service.retrieve(
                        photo,
                        top_k=5
                    )

                save_analysis_result(
                    request,
                    "retrieval",
                    results
                )

        messages.success(
            request,
            "Medical reference report retrieval completed."
        )

        return redirect("retrieve_reports")

    except ValueError as e:

        messages.error(request, str(e))

    except Exception:

        logger.exception("Report retrieval failed")

        messages.error(
            request,
            "Unable to retrieve medical reference reports."
        )

    return redirect("retrieve_reports")


# ==========================================================
# CORRUPTION ROBUSTNESS GET
# ==========================================================

def robustness(request):

    with analysis_lock:

        context = page_context(
            request,
            "robustness"
        )

        result = get_analysis_result(
            request,
            "robustness"
        )

        if result is not None:

            comparison = result["comparison"]

            images = result["corruption_images"]

            context.update({

                "image_preview":
                    images["original"]["image"],

                "corruption_images": images,

                "comparison": comparison,

                "models": comparison["models"],

                "corruption_summary":
                    comparison["corruption_summary"],

                "corruption_consensus":
                    comparison["corruption_consensus"],

                "consensus": comparison["consensus"],

                "analysis_completed": True

            })

        return render(
            request,
            "robustness.html",
            context
        )


# ==========================================================
# CORRUPTION ROBUSTNESS POST
# ==========================================================

def robustness_post(request):

    if request.method != "POST":

        return HttpResponseNotAllowed(["POST"])

    try:

        with analysis_lock:

            result = get_analysis_result(
                request,
                "robustness"
            )

            if result is None:

                with open_current_image(request) as photo:

                    # Generate original and corrupted images

                    images = generate_corruption_images(
                        photo
                    )

                    photo.seek(0)

                    # Evaluate four models

                    comparison = compare_uploaded_image(

                        photo,

                        include_corruptions=True

                    )

                result = {

                    "comparison": comparison,

                    "corruption_images": images

                }

                save_analysis_result(
                    request,
                    "robustness",
                    result
                )

                # Reuse original predictions from robustness
                # if classification has not been performed

                existing = get_analysis_result(
                    request,
                    "classification"
                )

                if existing is None:

                    clean_models = []

                    for model in comparison["models"]:

                        clean_model = dict(model)

                        clean_model["corruptions"] = []

                        clean_models.append(clean_model)

                    clean_result = {

                        "total_models":
                            comparison["total_models"],

                        "model_names":
                            comparison["model_names"],

                        "models": clean_models,

                        "primary_prediction":
                            comparison["primary_prediction"],

                        "consensus":
                            comparison["consensus"],

                        "corruption_enabled": False,

                        "corruption_summary": [],

                        "corruption_consensus": [],

                        "disclaimer":
                            comparison["disclaimer"]

                    }

                    save_analysis_result(

                        request,

                        "classification",

                        clean_result

                    )

        messages.success(
            request,
            "Corruption robustness analysis completed."
        )

        return redirect("robustness")

    except ValueError as e:

        messages.error(request, str(e))

    except Exception:

        logger.exception("Robustness analysis failed")

        messages.error(
            request,
            "Unable to complete corruption robustness analysis."
        )

    return redirect("robustness")


# ==========================================================
# RESEARCH PERFORMANCE
# ==========================================================

def performance(request):

    with analysis_lock:

        context = page_context(
            request,
            "performance"
        )

        try:

            data = get_performance_data()

            context.update({

                "performance": data,

                "classification_results":
                    data["classification"]["clean_comparison"],

                "framework_results":
                    data["frameworks"]["comparison"],

                "framework_agreement":
                    data["frameworks"]["agreement"],

                "robustness_summary":
                    data["classification"]["robustness_summary"],

                "conformal_summary":
                    data["conformal"]["robustness_summary"],

                "consensus_summary":
                    data["consensus"]["summary"],

                "graph_groups":
                    data["graphs"]["graph_groups"],

                "total_graphs":
                    data["graphs"]["total_graphs"]

            })

        except Exception:

            logger.exception("Performance loading failed")

            context["error"] = (
                "Unable to load research performance results."
            )

        return render(
            request,
            "performance.html",
            context
        )