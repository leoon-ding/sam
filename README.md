# SAM Web UI (SAM3 + SAM2)

This project provides a simple web interface to run automatic image segmentation with both `facebook/sam3` and `facebook/sam2.1-hiera-large`. You can compare SAM3 against SAM2 on images, upload videos for SAM3, and steer the result with visual prompts (boxes or points).

## Project Structure

- `backend/`: Contains the FastAPI server that loads the model and handles image processing.
- `frontend/`: Contains the simple HTML/JavaScript UI.
- `pyproject.toml`: The project file for Poetry, listing all dependencies.

## Setup and Installation

This project uses [Poetry](https://python-poetry.org/) for dependency management.

1.  **Clone the repository (or have the files in a local directory).**

2.  **Install dependencies:**
    Make sure you have Poetry installed. Navigate to the `sam-web-ui` directory and run:
    ```bash
    poetry install
    ```
    This will create a virtual environment and install all necessary Python packages, including PyTorch, Transformers, and FastAPI.

    *Note: The first time you run this, it will download several large model and library files, which may take some time.*

## How to Run

1.  **Start the backend server:**
    From the `sam-web-ui` directory, run the following command:
    ```bash
    poetry run uvicorn backend.main:app --host 0.0.0.0 --port 8000
    ```
    The server will start, and you will see a message indicating that the model is being loaded. This can take a minute and consume a significant amount of RAM.

2.  **Access the Web UI:**
    Once the server is running, open your web browser and go to:
    [http://localhost:8000](http://localhost:8000)

## How to Use

1.  **Upload media:** Click "Choose Image" and pick an image or video. (Video is supported only when using SAM3.)
2.  **Select model:** Switch between **SAM3** (default) and **SAM2** to compare results. SAM2 runs on images only.
3.  **Add prompts:**
    - **SAM3 (images):** Enter an optional text prompt and draw positive/negative bounding boxes on the original image to guide segmentation.
    - **SAM2 (images):** Click to add positive/negative points as prompts (text prompt is not used).
4.  **Tune parameters:** Set mask threshold, max masks to render, and for videos adjust frame stride / max frames.
5.  **Run:** Click **Run Segmentation**. Images return PNG overlays; videos return MP4 with masks.

## Visual Prompts at a Glance

- **Bounding boxes (SAM3 image mode):** Draw boxes to highlight or suppress regions. Use the positive/negative toggle to control intent.
- **Points (SAM2 image mode):** Click to add positive/negative points before running; at least one point is required.
- Prompts are ignored for SAM3 videos and are cleared automatically when you upload a new file.

## Example

Sample output from the UI:

![Segmented example](example.jpg)
