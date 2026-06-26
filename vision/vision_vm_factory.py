from vision.vision_viewmodel import VisionViewModel

class VisionVMFactory:
    """
    Factory class for creating and initializing VisionViewModel instances.
    This encapsulates the creation logic and ensures consistency.
    """

    @staticmethod
    def create(parameter: dict = {}) -> VisionViewModel:
        """
        Create and start a VisionViewModel instance.

        Returns:
            VisionViewModel: An initialized and running VisionViewModel object.
        """
        vm = VisionViewModel(parameter)
        vm.start()
        return vm
