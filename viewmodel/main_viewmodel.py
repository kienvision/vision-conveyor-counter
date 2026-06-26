from viewmodel.camera_viewmodel import CameraViewModel 

if __name__ == "__main__":

    camera_view_model = CameraViewModel()
    camera_view_model.frame_updated.connect(update_frame)
    camera_view_model.captured_frame_updated.connect(update_capture_frame)
