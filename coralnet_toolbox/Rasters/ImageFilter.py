from typing import Dict, List, Optional, Callable, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

from PyQt5.QtCore import QObject, pyqtSignal

from coralnet_toolbox.Rasters import RasterManager


# ----------------------------------------------------------------------------------------------------------------------
# Classes
# ----------------------------------------------------------------------------------------------------------------------


class ImageFilter(QObject):
    """
    Handles filtering of images based on various criteria.
    """
    # Signals
    filteringStarted = pyqtSignal()
    filteringFinished = pyqtSignal(list)  # Filtered paths
    filterProgress = pyqtSignal(int, int)  # Current, total
    
    def __init__(self, raster_manager: RasterManager):
        """
        Initialize the ImageFilter.
        
        Args:
            raster_manager (RasterManager): Reference to the raster manager
        """
        super().__init__()
        self.raster_manager = raster_manager
        self._is_filtering = False
        
    def filter_images(self, 
                      search_text: str = "",
                      search_label: str = "",
                      require_annotations: bool = False,
                      require_no_annotations: bool = False,
                      require_predictions: bool = False,
                      require_mask: bool = False,
                      allowed_raster_types: Optional[Set[str]] = None,
                      require_z_channel: bool = False,
                      require_checked: bool = False,
                      require_unverified: bool = False,
                      selected_paths: List[str] = None,
                      use_threading: bool = False,
                      callback: Callable = None,
                      allowed_paths: Optional[Set[str]] = None) -> List[str]:
        """
        Filter images based on various criteria.

        Args:
            search_text (str | Collection[str]): Image name search text, or
                exact image names (see Raster.matches_filter)
            search_label (str | Collection[str]): Label code search text, or
                exact label codes (see Raster.matches_filter)
            require_annotations (bool): Require images to have annotations
            require_no_annotations (bool): Require images to have no annotations
            require_predictions (bool): Require images to have predictions
            require_mask (bool): Require images to have a mask annotation
            require_checked (bool): Require images to have their checkbox ticked
            require_unverified (bool): Require images to have annotations awaiting review
            selected_paths (List[str]): List of paths to filter from
            use_threading (bool): Whether to use multithreading
            callback (Callable): Optional callback function to call when filtering is complete
            allowed_paths (Set[str], optional): Only show paths in this set; unlike
                selected_paths, an empty set shows nothing

        Returns:
            List[str]: List of filtered image paths
        """
        # If no filters are active, return all paths
        if not any([
            search_text,
            search_label,
            require_annotations,
            require_no_annotations,
            require_predictions,
            require_mask,
            require_z_channel,
            require_checked,
            require_unverified,
            allowed_raster_types is not None,
            allowed_paths is not None,
            selected_paths,
        ]):
            result = self.raster_manager.image_paths.copy()
            self.filteringStarted.emit()
            self.filteringFinished.emit(result)
            if callback:
                callback(result)
            return result
            
        # Use threading if requested
        if use_threading:
            return self._filter_with_threading(
                search_text, search_label, require_annotations,
                require_no_annotations, require_predictions, require_mask,
                allowed_raster_types, require_z_channel, require_checked,
                require_unverified, selected_paths, callback, allowed_paths
            )
        else:
            return self._filter_images_sync(
                search_text, search_label, require_annotations,
                require_no_annotations, require_predictions, require_mask,
                allowed_raster_types, require_z_channel, require_checked,
                require_unverified, selected_paths, callback, allowed_paths
            )

    def _filter_images_sync(self,
                            search_text: str,
                            search_label: str,
                            require_annotations: bool,
                            require_no_annotations: bool,
                            require_predictions: bool,
                            require_mask: bool,
                            allowed_raster_types: Optional[Set[str]],
                            require_z_channel: bool,
                            require_checked: bool,
                            require_unverified: bool,
                            selected_paths: List[str],
                            callback: Callable = None,
                            allowed_paths: Optional[Set[str]] = None) -> List[str]:
        """
        Filter images synchronously.
        
        Args: Same as filter_images but without use_threading
            
        Returns:
            List[str]: Filtered image paths
        """
        self._is_filtering = True
        self.filteringStarted.emit()
        
        # Get filtered paths from raster manager
        filtered_paths = self.raster_manager.get_filtered_paths(
            search_text=search_text,
            search_label=search_label,
            require_annotations=require_annotations,
            require_no_annotations=require_no_annotations,
            require_predictions=require_predictions,
            require_mask=require_mask,
            allowed_raster_types=allowed_raster_types,
            require_z_channel=require_z_channel,
            require_checked=require_checked,
            require_unverified=require_unverified,
            selected_paths=selected_paths,
            allowed_paths=allowed_paths
        )
        
        # Sort the filtered paths
        filtered_paths.sort()
        
        self._is_filtering = False
        self.filteringFinished.emit(filtered_paths)
        
        if callback:
            callback(filtered_paths)
            
        return filtered_paths
    
    def _filter_with_threading(self,
                               search_text: str,
                               search_label: str,
                               require_annotations: bool,
                               require_no_annotations: bool,
                               require_predictions: bool,
                               require_mask: bool,
                               allowed_raster_types: Optional[Set[str]],
                               require_z_channel: bool,
                               require_checked: bool,
                               require_unverified: bool,
                               selected_paths: List[str],
                               callback: Callable = None,
                               allowed_paths: Optional[Set[str]] = None) -> List[str]:
        """
        Filter images using multiple threads.
        
        Args: Same as filter_images but without use_threading
            
        Returns:
            List[str]: Filtered image paths
        """
        self._is_filtering = True
        self.filteringStarted.emit()
        
        filtered_paths = []
        
        # Get paths to filter
        paths_to_filter = self.raster_manager.image_paths
        total_paths = len(paths_to_filter)

        # Hashed once rather than rescanned per path: `selected_paths` is a
        # list, so testing membership inside the loop is O(n^2) overall.
        selected_lookup = None if selected_paths is None else set(selected_paths)
        
        # Use a thread pool to filter in parallel
        with ThreadPoolExecutor() as executor:
            # Submit all filtering tasks
            futures = {}
            for i, path in enumerate(paths_to_filter):
                # Skip if not in selected paths
                if selected_lookup is not None and path not in selected_lookup:
                    continue
                if allowed_paths is not None and path not in allowed_paths:
                    continue

                # Get raster from manager
                raster = self.raster_manager.get_raster(path)
                if not raster:
                    continue
                    
                # Submit filtering task
                future = executor.submit(
                    raster.matches_filter,
                    search_text=search_text,
                    search_label=search_label,
                    require_annotations=require_annotations,
                    require_no_annotations=require_no_annotations,
                    require_predictions=require_predictions,
                    require_mask=require_mask,
                    allowed_raster_types=allowed_raster_types,
                    require_z_channel=require_z_channel,
                    require_checked=require_checked,
                    require_unverified=require_unverified,
                )
                futures[future] = path
            
            # Process results as they complete
            completed = 0
            for future in as_completed(futures):
                path = futures[future]
                completed += 1
                
                # Emit progress
                self.filterProgress.emit(completed, total_paths)
                
                # Add path if it matches filter
                if future.result():
                    filtered_paths.append(path)
        
        # Sort the filtered paths
        filtered_paths.sort()
        
        self._is_filtering = False
        self.filteringFinished.emit(filtered_paths)
        
        if callback:
            callback(filtered_paths)
            
        return filtered_paths
    
    @property
    def is_filtering(self) -> bool:
        """Get whether filtering is in progress."""
        return self._is_filtering