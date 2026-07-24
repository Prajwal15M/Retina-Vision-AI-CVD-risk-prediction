# ── ADD THESE LINES near the top of main.py (after other imports) ────
# from fundus_validator import validate_fundus
# import cv2   ← add opencv-python to requirements.txt too


# ── ADD THIS ENDPOINT to main.py ─────────────────────────────────────
# Call this from React immediately after the user selects a file,
# before they even proceed to Step 2. Gives instant feedback on upload.

@app.post("/validate-image")
async def validate_image_endpoint(image: UploadFile = File(...)):
    """
    Quick fundus image validation.
    Call this right after file selection in your React upload component
    to give instant feedback before the user proceeds to Patient Info.
    """
    allowed_types = {"image/jpeg", "image/png", "image/jpg"}
    if image.content_type not in allowed_types:
        return JSONResponse(
            status_code=422,
            content={
                "valid": False,
                "error": "Invalid file type. Please upload a JPG or PNG image."
            }
        )

    img_bytes = await image.read()

    # File size check (10MB max)
    if len(img_bytes) > 10 * 1024 * 1024:
        return JSONResponse(
            status_code=422,
            content={
                "valid": False,
                "error": "File is too large. Maximum size is 10MB."
            }
        )

    result = validate_fundus(img_bytes)

    if not result.is_fundus:
        return JSONResponse(
            status_code=422,
            content={
                "valid": False,
                "error": result.reason,
                "diagnostic": result.scores   # useful during development; remove in production
            }
        )

    return JSONResponse(content={"valid": True, "diagnostic": result.scores})


# ── ALSO UPDATE your existing /predict endpoint ───────────────────────
# Add these lines at the very start of the predict() function body,
# BEFORE the image model prediction block, to validate on every submission too:

# img_bytes = await image.read()
#
# validation = validate_fundus(img_bytes)
# if not validation.is_fundus:
#     raise HTTPException(
#         status_code=422,
#         detail=validation.reason
#     )
#
# (then continue with the rest of predict() as before,
#  using img_bytes instead of calling await image.read() again)
