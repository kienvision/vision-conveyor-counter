from plc.plc_viewmodel import PLCViewModel

class PLCVMFactory:
    """
    Factory class for creating and initializing CameraViewModel instances.
    This encapsulates the creation logic and ensures consistency.
    """

    @staticmethod
    def create(parameter: dict = {}) -> PLCViewModel:
        """
        Create and start a CameraViewModel instance.

        Args:
            camera_id (str): Identifier for the camera.

        Returns:
            CameraViewModel: An initialized and running CameraViewModel object.
        """
        vm = PLCViewModel(parameter)
        vm.start()
        return vm
