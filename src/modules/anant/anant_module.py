from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QSlider, QPushButton, QComboBox, QStackedWidget, QDoubleSpinBox, QGridLayout, QSpinBox
from PySide6.QtCore import Qt, Signal
import numpy as np
import imageio
import skimage.filters
import skimage.morphology
from skimage.color import rgb2gray
from scipy.ndimage import convolve

from modules.i_image_module import IImageModule
from image_data_store import ImageDataStore

#--- Functions for Image Manipulation ---
def StripSwap(image: np.ndarray, strips: int):
    swap = np.array_split(image, strips, axis=1)
    for i in range(0,len(swap) -1, 2):
        swap[i], swap[i+1] = swap[i+1], swap[i]
    return np.concatenate(swap, axis=1)

def SineWave(image: np.ndarray, amplitude=20, frequency=0.05):
        """
        Applies a sine wave distortion to the image rows.
        """
        if image.ndim == 3:
                h, w, c = image.shape
        else:
            h, w = image.shape
                
        rows, cols = np.indices((h, w))
        
        shift = (amplitude * np.sin(frequency * rows)).astype(int)
        shifted_cols = (cols + shift) % w  
        
        if image.ndim == 3:
            return image[rows, shifted_cols, :]
        else:
            return image[rows, shifted_cols]

def Pixelate(image:np.ndarray, block):
    h, w = image.shape[:2]

    row_index = (np.arange(h) // block) * block
    col_index = (np.arange(w) // block) * block

    return image[row_index[:,np.newaxis], col_index]

def Convolution(image: np.ndarray, kernel):
    """
    Applies a 3x3 convolution kernel to an image using pure NumPy.
    """
    if image.ndim == 2:
        image = image[:, :, np.newaxis] # Add channel dim for uniform processing
    
    H, W, C = image.shape
    
    pad_width = ((1, 1), (1, 1), (0, 0))
    image_padded = np.pad(image, pad_width, mode='edge')
    
    output = np.zeros_like(image, dtype=np.float64)

    for i in range(3):
        for j in range(3):
            region = image_padded[i : i + H, j : j + W, :]
            weight = kernel[i, j]
            output += region * weight
            
    output = np.clip(output, 0, 255).astype(np.uint8)
    
    # Return 2D if input was 2D
    if output.shape[2] == 1:
        return output[:, :, 0]
        
    return output

# --- Parameter Widgets for Different Operations ---
class BaseParamsWidget(QWidget):
    """Base class for parameter widgets to ensure a consistent interface."""
    def get_params(self) -> dict:
        raise NotImplementedError

class NoParamsWidget(BaseParamsWidget):
    """A placeholder widget for operations with no parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        label = QLabel("This operation has no parameters.")
        label.setStyleSheet("font-style: italic; color: gray;")
        layout.addWidget(label)
        layout.addStretch()

    def get_params(self) -> dict:
        return {}

class AnantControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, module_manager, parent=None):
        super().__init__(parent)
        self.module_manager = module_manager
        self.param_widgets = {}
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))

        layout.addWidget(QLabel("Operation:"))
        self.operation_selector = QComboBox()
        layout.addWidget(self.operation_selector)

        self.params_stack = QStackedWidget()
        layout.addWidget(self.params_stack)

        # Define operations and their corresponding parameter widgets
        operations = {
            "Strip Swap": StripSwapParamsWidget,
            "Sine Wave Distortion": SineWaveParamsWidget,
            "Pixelate": PixelateParamsWidget,
            "Convolution": ConvolutionParamsWidget
        }

        for name, widget_class in operations.items():
            widget = widget_class()
            self.params_stack.addWidget(widget)
            self.param_widgets[name] = widget
            self.operation_selector.addItem(name)

        self.apply_button = QPushButton("Apply Processing")
        layout.addWidget(self.apply_button)

        self.rotate_button = QPushButton("Rotate 90°")
        layout.addWidget(self.rotate_button)

        self.apply_button.clicked.connect(self._on_apply_clicked)
        self.rotate_button.clicked.connect(self._on_rotate_clicked)
        self.operation_selector.currentTextChanged.connect(self._on_operation_changed)

    def _on_apply_clicked(self):
        operation_name = self.operation_selector.currentText()
        active_widget = self.param_widgets[operation_name]
        params = active_widget.get_params()
        params['operation'] = operation_name
        self.process_requested.emit(params)

    def _on_rotate_clicked(self):
        """Rotates the currently loaded image and updates the store."""
        store = ImageDataStore()
        image_data, metadata, session_id = store.get_image()

        if image_data is not None:
            rotated_image = np.rot90(image_data, k=1, axes=(0, 1))
            store.set_image(rotated_image, metadata, session_id)
            display_meta = metadata.copy()
            display_meta['layer_name'] = 'Original' 

            if self.module_manager:
                self.module_manager.image_loaded_and_processed.emit(rotated_image, display_meta, session_id)

    def _on_operation_changed(self, operation_name: str):
        if operation_name in self.param_widgets:
            self.params_stack.setCurrentWidget(self.param_widgets[operation_name])

class StripSwapParamsWidget(BaseParamsWidget):
    """A widget for Strip Swap parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Number of Strips:"))

        self.strips_spinbox = QSpinBox()
        self.strips_spinbox.setMinimum(2)    
        self.strips_spinbox.setMaximum(500) 
        self.strips_spinbox.setValue(100)   
        
        layout.addWidget(self.strips_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'num_strips': self.strips_spinbox.value()}

class SineWaveParamsWidget(BaseParamsWidget):
    """A widget for Sine Wave Distortion parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Amplitude Control
        layout.addWidget(QLabel("Amplitude (Shift Amount):"))
        self.amp_spinbox = QDoubleSpinBox()
        self.amp_spinbox.setMinimum(0.0)
        self.amp_spinbox.setMaximum(100.0)
        self.amp_spinbox.setValue(20.0)
        layout.addWidget(self.amp_spinbox)

        # Frequency Control
        layout.addWidget(QLabel("Frequency (Number of Waves):"))
        self.freq_spinbox = QDoubleSpinBox()
        self.freq_spinbox.setMinimum(0.05)
        self.freq_spinbox.setMaximum(50.0)
        self.freq_spinbox.setValue(0.05)
        layout.addWidget(self.freq_spinbox)
        
        layout.addStretch()

    def get_params(self) -> dict:
        return {
            'amplitude': self.amp_spinbox.value(),
            'frequency': self.freq_spinbox.value()
        }

class PixelateParamsWidget(BaseParamsWidget):
    """A widget for Pixelation parameters."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Pixel Size (Block Size):"))
        self.block_size_spinbox = QSpinBox()
        self.block_size_spinbox.setMinimum(2)
        self.block_size_spinbox.setMaximum(200)
        self.block_size_spinbox.setValue(50)
        layout.addWidget(self.block_size_spinbox)
        layout.addStretch()

    def get_params(self) -> dict:
        return {'block_size': self.block_size_spinbox.value()}

class ConvolutionParamsWidget(BaseParamsWidget):
    """A widget for defining a 3x3 convolution kernel."""
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("3x3 Kernel:"))
        
        grid_layout = QGridLayout()
        self.kernel_inputs = []
        for r in range(3):
            row_inputs = []
            for c in range(3):
                spinbox = QDoubleSpinBox()
                spinbox.setMinimum(-100.0)
                spinbox.setMaximum(100.0)
                spinbox.setValue(0.0)

                if r == 1 and c == 1:
                    spinbox.setValue(1.0)
                grid_layout.addWidget(spinbox, r, c)
                row_inputs.append(spinbox)
            self.kernel_inputs.append(row_inputs)
        layout.addLayout(grid_layout)

    def get_params(self) -> dict:
        kernel = np.array([[spinbox.value() for spinbox in row] for row in self.kernel_inputs])
        return {'kernel': kernel}

class AnantImageModule(IImageModule):
    def __init__(self):
        super().__init__()
        self._controls_widget = None

    def get_name(self) -> str:
        return "Anant"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        if self._controls_widget is None:
            self._controls_widget = AnantControlsWidget(module_manager, parent)
            # The widget's signal is connected to the module's handler
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget

    
    def _handle_processing_request(self, params: dict):
        # Here, the module needs a way to trigger processing in the main app
        # The control widget now has a valid reference to the module manager
        if self._controls_widget and self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)

    def load_image(self, file_path: str):
        try:
            image_data = imageio.imread(file_path)
            # Ensure 2D images are correctly shaped (e.g., handle grayscale vs RGB)
            if image_data.ndim == 3 and image_data.shape[2] in [3, 4]: # RGB or RGBA
                # napari handles this well, but for processing, sometimes a single channel is needed
                pass
            elif image_data.ndim == 2: # Grayscale
                # image_data = image_data[np.newaxis, :] # Add a channel dimension for consistency if desired
                pass
            else:
                print(f"Warning: Unexpected image dimensions {image_data.shape}")

            metadata = {'name': file_path.split('/')[-1]}
            # Add more metadata: original_shape, file_size, etc.
            return True, image_data, metadata, None # Session ID generated by store
        except Exception as e:
            print(f"Error loading 2D image {file_path}: {e}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        processed_data = image_data.copy()

        operation = params.get('operation')

        if operation == "Strip Swap":
            num_strips = params.get('num_strips', 100)
            processed_data = StripSwap(processed_data, num_strips)
        elif operation == "Sine Wave Distortion":
            amplitude = params.get('amplitude', 20.0)
            frequency = params.get('frequency', 0.05)
            processed_data = SineWave(processed_data, amplitude, frequency)
        elif operation == "Pixelate":
            block_size = params.get('block_size', 10)
            processed_data = Pixelate(processed_data, block_size)
        elif operation == "Convolution":
            kernel = params.get('kernel')
            if kernel is not None:
                processed_data = Convolution(processed_data, kernel)

        # Ensure output data type is consistent (e.g., convert back to uint8 if processing changed it)
        processed_data = processed_data.astype(image_data.dtype)

        return processed_data