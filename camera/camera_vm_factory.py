from camera.camera_viewmodel import CameraViewModel

class CameraVMFactory:
    """
    Factory class for creating and initializing CameraViewModel instances.
    This encapsulates the creation logic and ensures consistency.
    """

    @staticmethod
    def create(camera_id: str = "default") -> CameraViewModel:
        """
        Create and start a CameraViewModel instance.

        Args:
            camera_id (str): Identifier for the camera.

        Returns:
            CameraViewModel: An initialized and running CameraViewModel object.
        """
        vm = CameraViewModel(camera_id)
        vm.start()
        return vm
